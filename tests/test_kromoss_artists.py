import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.kromoss_artists import (
    _CACHE,
    format_resolved_artists,
    inject_kromoss_artists_into_conditioning,
    load_embedding_table,
    load_vocab_index,
    parse_artist_spec,
    read_safetensors_metadata,
    search_artists,
)
from nodes.kromoss_artist_node import UltimateRefinerKromossArtistEmbeddings


def _write_mock_artist_safetensors(directory: Path, name: str = "artist_embeddings_nolora.safetensors", include_embedded_vocab: bool = True) -> Path:
    artists = ["wlop", "yuumei", "ruu_(tksymkw)", "ask_(askzy)"]
    counts = {"wlop": 1200, "yuumei": 900, "ruu_(tksymkw)": 450, "ask_(askzy)": 300}
    vocab_payload = {"version": 1, "artists": artists, "counts": counts}

    torch.manual_seed(42)
    table = torch.randn((4, 4096), dtype=torch.float32)
    meta = {"vocab_json": json.dumps(vocab_payload)} if include_embedded_vocab else {}
    out_path = directory / name
    save_file({"weight": table}, str(out_path), metadata=meta)
    if not include_embedded_vocab:
        out_path.with_suffix(".json").write_text(json.dumps(vocab_payload), encoding="utf-8")
    return out_path


class TestKromossArtistEmbeddings(unittest.TestCase):
    def setUp(self):
        _CACHE.clear()

    def test_01_embedded_vocab_sidecar_and_search_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            emb_path = _write_mock_artist_safetensors(tmp_dir, include_embedded_vocab=True)

            meta = read_safetensors_metadata(emb_path)
            self.assertIn("vocab_json", meta)

            vocab = load_vocab_index(emb_path)
            self.assertEqual(vocab.artists[0], "wlop")
            self.assertEqual(vocab.ranked[0], ("wlop", 1200))

            # Prefix search & ranking without loading weights
            hits = search_artists(str(emb_path), query="wl", limit=10)
            self.assertTrue(hits["available"])
            self.assertEqual(hits["total"], 4)
            self.assertEqual(hits["artists"][0]["name"], "wlop")

            # Sidecar JSON fallback when embedded vocab_json is absent
            emb_sidecar = _write_mock_artist_safetensors(
                tmp_dir, name="sidecar_table.safetensors", include_embedded_vocab=False
            )
            v2 = load_vocab_index(emb_sidecar)
            self.assertEqual(len(v2.artists), 4)

    def test_02_parse_artist_spec_weights_and_unknown_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = _write_mock_artist_safetensors(Path(tmp))
            vocab = load_vocab_index(emb_path)

            resolved, skipped = parse_artist_spec(
                "@wlop, @yuumei:0.8, (@ruu (tksymkw):1.25), @nonexistent_artist",
                vocab,
                unknown_policy="warn_and_skip",
            )
            self.assertEqual([r.index for r in resolved], [0, 1, 2])
            self.assertAlmostEqual(resolved[1].weight, 0.8, places=4)
            self.assertAlmostEqual(resolved[2].weight, 1.25, places=4)
            self.assertEqual(skipped, ["nonexistent_artist"])
            self.assertEqual(format_resolved_artists(resolved), "@wlop, @yuumei:0.8, @ruu_(tksymkw):1.25")

            with self.assertRaises(ValueError) as ctx:
                parse_artist_spec("@wlopp", vocab, unknown_policy="error")
            self.assertIn("@wlop", str(ctx.exception))

    def test_03_conditioning_injection_concat_blend_and_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = _write_mock_artist_safetensors(Path(tmp))
            table, vocab = load_embedding_table(emb_path)
            resolved, _ = parse_artist_spec("@wlop, @yuumei", vocab)

            base_tensor = torch.randn((1, 12, 4096), dtype=torch.bfloat16)
            base_mask = torch.ones((1, 12), dtype=torch.long)
            cond = [[base_tensor, {"attention_mask": base_mask}]]

            # 1. No-op when strength == 0 or empty
            same = inject_kromoss_artists_into_conditioning(cond, table, resolved, strength=0.0)
            self.assertIs(same, cond)

            # 2. Concat mode at strength=1.0: [1, 14, 4096], mask [1, 14], NO context_attention_bias added
            out_concat = inject_kromoss_artists_into_conditioning(cond, table, resolved, mode="concat", strength=1.0)
            self.assertEqual(tuple(out_concat[0][0].shape), (1, 14, 4096))
            self.assertEqual(out_concat[0][0].dtype, torch.bfloat16)
            self.assertEqual(tuple(out_concat[0][1]["attention_mask"].shape), (1, 14))
            self.assertNotIn("context_attention_bias", out_concat[0][1])

            # 3. Weighted concat + length_comp adds exact context_attention_bias [1, 14]
            weighted, _ = parse_artist_spec("@wlop:1.5", vocab)
            out_w = inject_kromoss_artists_into_conditioning(
                cond, table, weighted, mode="concat", strength=1.0, bias_mapping="linear", length_comp=0.4, ref_tokens=6
            )
            self.assertEqual(tuple(out_w[0][0].shape), (1, 13, 4096))
            bias = out_w[0][1]["context_attention_bias"]
            self.assertEqual(tuple(bias.shape), (1, 13))
            self.assertGreater(float(bias[0, 0]), 1.0)
            self.assertAlmostEqual(float(bias[0, 1]), 0.0, places=5)

            # 4. Blend mode: single norm-preserving prefix token [1, 13, 4096]
            out_blend = inject_kromoss_artists_into_conditioning(cond, table, resolved, mode="blend", strength=1.0)
            self.assertEqual(tuple(out_blend[0][0].shape), (1, 13, 4096))
            expected_norm = 0.5 * (table[0].norm() + table[1].norm())
            self.assertAlmostEqual(float(out_blend[0][0][0, 0].float().norm()), float(expected_norm), places=1)

            # 5. Hidden dim mismatch raises ValueError
            bad_cond = [[torch.randn((1, 8, 2048)), {}]]
            with self.assertRaises(ValueError):
                inject_kromoss_artists_into_conditioning(bad_cond, table, resolved)

    def test_04_node_dual_positive_and_hires_positive_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = _write_mock_artist_safetensors(Path(tmp))
            node = UltimateRefinerKromossArtistEmbeddings()
            pos = [[torch.randn((1, 10, 4096), dtype=torch.float32), {}]]
            hires_pos = [[torch.randn((1, 18, 4096), dtype=torch.float32), {}]]

            # Bypass when artists is empty
            p_bp, h_bp, res_bp = node.apply_artists(
                positive=pos,
                embeddings_file=str(emb_path),
                artists="",
                hires_positive_opt=hires_pos,
            )
            self.assertIs(p_bp, pos)
            self.assertIs(h_bp, hires_pos)
            self.assertEqual(res_bp, "")

            # Dual injection into both positive and hires_positive_opt
            p_out, h_out, res_str = node.apply_artists(
                positive=pos,
                embeddings_file=str(emb_path),
                artists="@wlop, @yuumei:0.8",
                mode="concat",
                strength=1.0,
                hires_positive_opt=hires_pos,
            )
            self.assertEqual(tuple(p_out[0][0].shape), (1, 12, 4096))
            self.assertEqual(tuple(h_out[0][0].shape), (1, 20, 4096))
            self.assertEqual(res_str, "@wlop, @yuumei:0.8")

    def test_05_auto_download_on_empty_artists_and_autocomplete_search(self):
        import time
        from unittest.mock import patch
        import core.kromoss_artists as ka

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            target_file = tmp_dir / ka.HF_DEFAULT_FILENAME
            dl_calls = []

            def fake_find():
                return target_file if target_file.is_file() else None

            def fake_ensure():
                dl_calls.append("downloaded")
                _write_mock_artist_safetensors(tmp_dir, name=ka.HF_DEFAULT_FILENAME)
                return target_file

            ka._DOWNLOAD_STATE["running"] = False
            ka._DOWNLOAD_STATE["error"] = ""
            node = UltimateRefinerKromossArtistEmbeddings()
            pos = [[torch.randn((1, 8, 4096), dtype=torch.float32), {}]]
            hires = [[torch.randn((1, 12, 4096), dtype=torch.float32), {}]]

            with (
                patch.object(ka, "_find_existing_default_embeddings", side_effect=fake_find),
                patch.object(ka, "ensure_downloaded_default_embeddings", side_effect=fake_ensure),
            ):
                # 1. Running workflow with empty artists + Auto-Download prefetches while staying bit-exact bypass
                p_out, h_out, res_str = node.apply_artists(
                    positive=pos,
                    embeddings_file=ka.AUTO_DOWNLOAD_CHOICE,
                    artists="",
                    hires_positive_opt=hires,
                )
                self.assertEqual(dl_calls, ["downloaded"])
                self.assertIs(p_out, pos)
                self.assertIs(h_out, hires)
                self.assertEqual(res_str, "")

                # 2. Removing file -> search_artists(..., auto_download=True) triggers background dl then returns hits
                target_file.unlink()
                dl_calls.clear()
                res1 = ka.search_artists(ka.AUTO_DOWNLOAD_CHOICE, query="wl", auto_download=True)
                self.assertFalse(res1["available"])
                for _ in range(30):
                    if target_file.is_file() and not ka._DOWNLOAD_STATE["running"]:
                        break
                    time.sleep(0.05)
                res2 = ka.search_artists(ka.AUTO_DOWNLOAD_CHOICE, query="wl", auto_download=True)
                self.assertTrue(res2["available"])
                self.assertEqual(res2["artists"][0]["name"], "wlop")

    def test_06_auto_update_etag_sha256_atomic_swap_throttle_and_offline_fallback(self):
        import hashlib
        from unittest.mock import patch
        import core.kromoss_artists as ka

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            emb_path = _write_mock_artist_safetensors(tmp_dir, name=ka.HF_DEFAULT_FILENAME)
            orig_bytes = emb_path.read_bytes()
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            # Build a newer replacement safetensors table with an extra artist ("new_artist_v2")
            staged_dir = tmp_dir / "remote"
            staged_dir.mkdir()
            artists_v2 = ["wlop", "yuumei", "ruu_(tksymkw)", "ask_(askzy)", "new_artist_v2"]
            counts_v2 = {"wlop": 1200, "yuumei": 900, "ruu_(tksymkw)": 450, "ask_(askzy)": 300, "new_artist_v2": 9999}
            table_v2 = torch.randn((5, 4096), dtype=torch.float32)
            v2_path = staged_dir / ka.HF_DEFAULT_FILENAME
            save_file(
                {"weight": table_v2},
                str(v2_path),
                metadata={"vocab_json": json.dumps({"version": 2, "artists": artists_v2, "counts": counts_v2})},
            )
            v2_bytes = v2_path.read_bytes()
            v2_sha = hashlib.sha256(v2_bytes).hexdigest()

            def reset_check_state():
                ka._UPDATE_CHECK_STATE["checked_once"] = False
                ka._UPDATE_CHECK_STATE["last_check"] = 0.0
                ka._UPDATE_CHECK_STATE["checking"] = False

            # 1. Matching ETag + size -> 0 downloads
            reset_check_state()
            dl_count = 0

            def fake_dl(target):
                nonlocal dl_count
                dl_count += 1
                target.write_bytes(v2_bytes)
                return target

            with (
                patch.object(ka, "_fetch_remote_default_meta", return_value={"etag": orig_sha, "size": len(orig_bytes)}),
                patch.object(ka, "_download_default_embeddings_to", side_effect=fake_dl),
            ):
                r_same = ka.check_and_update_default_embeddings(emb_path, force=True)
                self.assertTrue(r_same["checked"])
                self.assertFalse(r_same["updated"])
                self.assertEqual(dl_count, 0)

            # 2. Offline / network error -> silently preserves local file untouched and marks checked_once
            reset_check_state()
            with patch.object(ka, "_fetch_remote_default_meta", side_effect=OSError("offline")):
                r_off = ka.check_and_update_default_embeddings(emb_path, force=False)
                self.assertFalse(r_off["checked"])
                self.assertFalse(r_off["updated"])
                self.assertEqual(emb_path.read_bytes(), orig_bytes)

            # 3. Once-per-session guard skips repeat checks unless force=True
            head_calls = []

            def fake_head(timeout=5.0):
                head_calls.append(timeout)
                return {"etag": v2_sha, "size": len(v2_bytes)}

            with (
                patch.object(ka, "_fetch_remote_default_meta", side_effect=fake_head),
                patch.object(ka, "_download_default_embeddings_to", side_effect=fake_dl),
            ):
                r_throttled = ka.check_and_update_default_embeddings(emb_path, force=False)
                self.assertFalse(r_throttled["checked"])
                self.assertEqual(len(head_calls), 0)

                # 4. force=True detects new ETag/size, swaps atomically, and invalidates _CACHE
                r_upd = ka.check_and_update_default_embeddings(emb_path, force=True)
                self.assertTrue(r_upd["checked"])
                self.assertTrue(r_upd["updated"])
                self.assertEqual(r_upd["artist_count"], 5)
                self.assertEqual(dl_count, 1)

                hits = ka.search_artists(str(emb_path), query="new_artist", auto_update=False)
                self.assertEqual(hits["total"], 5)
                self.assertEqual(hits["artists"][0]["name"], "new_artist_v2")

            # 5. Artist autocomplete default limit is 80 (independently of base tag autocomplete)
            many_artists = [f"artist_{i:03d}" for i in range(95)]
            many_counts = {a: 1000 - i for i, a in enumerate(many_artists)}
            many_path = tmp_dir / "many_artists.safetensors"
            save_file(
                {"weight": torch.randn((95, 64), dtype=torch.float32)},
                str(many_path),
                metadata={"vocab_json": json.dumps({"version": 1, "artists": many_artists, "counts": many_counts})},
            )
            hits_many = ka.search_artists(str(many_path), query="artist_", auto_update=False)
            self.assertEqual(len(hits_many["artists"]), 80)

            # 6. Custom embedding filenames are never treated as HF default
            self.assertTrue(ka._is_hf_default_selection(ka.AUTO_DOWNLOAD_CHOICE))
            self.assertTrue(ka._is_hf_default_selection(ka.HF_DEFAULT_FILENAME))
            self.assertFalse(ka._is_hf_default_selection("my_custom_artists.safetensors"))


if __name__ == "__main__":
    unittest.main()
