"""Extrae en una sola pasada los datos reales de Qwen 3.5 9B (.gguf) para el explorador HTML interactivo.

Obtiene:
1. Activaciones reales de 6 neuronas representativas en 8 pisos (1, 4, 8, 16, 20, 24, 28, 32) para 6 frases reales.
2. Cuánto empuja cada piso anterior (vía el elevador central de 4,096 cables) para encender cada neurona.
3. Qué palabras reales del diccionario empuja cada neurona cuando se enciende, y cuáles predice cada piso.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from analisis_multivariante import CORPUS, rms_norm, silu
from gguf_reader import GGUFModel, resolve_ollama_gguf


def main() -> None:
    t0 = time.perf_counter()
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "datos"
    b = np.load(data_dir / "gguf_qwen35_internal_states.npz", allow_pickle=True)
    states = b["states"]  # (33, 36, 4096)
    categories = b["categories"]

    pick_idx = [0, 2, 12, 20, 24, 25]
    layer_numbers = [1, 4, 8, 16, 20, 24, 28, 32]
    pred_layers = [8, 20, 24, 32]

    with GGUFModel(resolve_ollama_gguf("qwen3.5", "9b"), load_vocab=True) as model:
        w_output_norm = model.get_tensor("output_norm.weight")
        floor_data: dict[str, list[dict]] = {}
        neuron_down_vecs: list[np.ndarray] = []
        neuron_keys: list[tuple[str, int]] = []

        # Compute MLP neuron activations per selected layer
        for layer_number in layer_numbers:
            layer_idx = layer_number - 1
            is_ssm = f"blk.{layer_idx}.ssm_out.weight" in model.tensors
            norm_before_mlp = rms_norm(
                states[layer_number - 1],
                model.get_tensor(f"blk.{layer_idx}.post_attention_norm.weight"),
            )
            w_gate = model.get_tensor(f"blk.{layer_idx}.ffn_gate.weight")
            w_up = model.get_tensor(f"blk.{layer_idx}.ffn_up.weight")
            w_down = model.get_tensor(f"blk.{layer_idx}.ffn_down.weight")  # (4096, 12288)

            signed_activations = silu(norm_before_mlp @ w_gate.T) * (norm_before_mlp @ w_up.T)  # (36, 12288)
            mlp_activations = np.abs(signed_activations)

            chosen: list[int] = []
            for target_count, category_name in ((2, "python_code"), (4, "spanish_dialog"), (6, "math_stats")):
                category_mask = categories == category_name
                # Selectivity ratio + magnitude so neurons are clear specialists
                mean_in = mlp_activations[category_mask].mean(0)
                mean_out = mlp_activations[~category_mask].mean(0) + 0.15
                score = mean_in * (mean_in / mean_out)
                for neuron_idx in np.argsort(score)[::-1]:
                    neuron_idx_int = int(neuron_idx)
                    if neuron_idx_int not in chosen:
                        chosen.append(neuron_idx_int)
                        if len(chosen) >= target_count:
                            break

            neurons_meta: list[dict] = []
            for order_idx, neuron_idx in enumerate(chosen):
                domain = "python_code" if order_idx < 2 else ("spanish_dialog" if order_idx < 4 else "math_stats")
                gate_dir = w_gate[neuron_idx] / (np.linalg.norm(w_gate[neuron_idx]) + 1e-9)
                up_dir = w_up[neuron_idx] / (np.linalg.norm(w_up[neuron_idx]) + 1e-9)
                read_dir = gate_dir + up_dir
                read_dir /= np.linalg.norm(read_dir) + 1e-9

                domain_indices = np.where(categories == domain)[0]
                # Mean sign of neuron when active on its domain so pushed words match its true sign!
                mean_sign = float(np.sign(np.mean(signed_activations[domain_indices, neuron_idx]))) or 1.0
                down_vec = w_down[:, neuron_idx] * mean_sign  # (4096,)

                # Upstream contributions: include Layer 0 (initial embedding) + previous checkpoint bands
                upstream_contribs: dict[str, float] = {}
                emb_score = float(np.mean(np.abs(states[0, domain_indices] @ read_dir)))
                upstream_contribs["0"] = round(emb_score, 3)
                for prev_layer in [f for f in layer_numbers if f < layer_number]:
                    prev_idx_start = 0 if prev_layer == 1 else layer_numbers[layer_numbers.index(prev_layer) - 1]
                    delta_band = states[prev_layer, domain_indices] - states[prev_idx_start, domain_indices]
                    band_score = float(np.mean(np.abs(delta_band @ read_dir)))
                    upstream_contribs[str(prev_layer)] = round(band_score, 3)

                # Top 4 residual dimensions (out of 4,096) that this neuron reads & writes most strongly
                top_read_cables = [int(dim) + 1 for dim in np.argsort(np.abs(w_gate[neuron_idx]))[-4:][::-1]]
                top_write_cables = [int(dim) + 1 for dim in np.argsort(np.abs(w_down[:, neuron_idx]))[-4:][::-1]]

                neuron_down_vecs.append(down_vec / (np.linalg.norm(down_vec) + 1e-9))
                neuron_keys.append((str(layer_number), len(neurons_meta)))

                neurons_meta.append(
                    {
                        "id_1based": neuron_idx + 1,
                        "floor": layer_number,
                        "floor_type": "Memoria Rápida (SSM)" if is_ssm else "Atención Completa",
                        "domain": domain,
                        "vals_by_pick": [round(float(mlp_activations[sent_i, neuron_idx]), 2) for sent_i in pick_idx],
                        "mean_py": round(float(mlp_activations[categories == "python_code", neuron_idx].mean()), 2),
                        "mean_es": round(float(mlp_activations[categories == "spanish_dialog", neuron_idx].mean()), 2),
                        "mean_ma": round(float(mlp_activations[categories == "math_stats", neuron_idx].mean()), 2),
                        "upstream_floors": upstream_contribs,
                        "write_norm": round(float(np.linalg.norm(w_down[:, neuron_idx])), 3),
                        "top_read_cables": top_read_cables,
                        "top_write_cables": top_write_cables,
                        "pushed_words": [],
                    }
                )
            floor_data[str(layer_number)] = neurons_meta
            print(f"Layer {layer_number:2d} extracted ({time.perf_counter() - t0:.1f}s)", flush=True)

        # Single pass over output.weight (248,320 x 4,096) for BOTH sentence predictions (24) and neuron pushed words (48)!
        state_queries: list[np.ndarray] = []
        state_keys: list[tuple[int, int]] = []
        for check_layer in pred_layers:
            normed = rms_norm(states[check_layer, pick_idx], w_output_norm)  # (6, 4096)
            for pick_pos in range(len(pick_idx)):
                state_queries.append(normed[pick_pos])
                state_keys.append((pick_pos, check_layer))

        query_matrix = np.vstack(state_queries + neuron_down_vecs).astype(np.float32)  # (72, 4096)
        n_queries = query_matrix.shape[0]
        best_lists: list[list[tuple[float, int]]] = [[] for _ in range(n_queries)]

        output_info = model.tensors["output.weight"] if "output.weight" in model.tensors else model.tensors["token_embd.weight"]
        vocab_dim, _ = output_info.dims
        from gguf_reader import GGML_BLOCK_SPEC, dequantize_buffer
        block_elems, block_bytes = GGML_BLOCK_SPEC[output_info.ggml_type]
        row_bytes = (vocab_dim // block_elems) * block_bytes
        mmap_view = memoryview(model._mm)
        tensor_base_offset = model.data_offset + output_info.offset

        for vocab_start in range(0, len(model.vocab), 16384):
            vocab_end = min(vocab_start + 16384, len(model.vocab))
            with mmap_view[tensor_base_offset + vocab_start * row_bytes : tensor_base_offset + vocab_end * row_bytes] as raw_slice:
                output_chunk = dequantize_buffer(raw_slice, output_info.ggml_type).reshape(vocab_end - vocab_start, vocab_dim)
            scores = query_matrix @ output_chunk.T  # (72, chunk)
            top_indices = np.argpartition(scores, -6, axis=1)[:, -6:]
            for query_idx in range(n_queries):
                for local_tok_idx in top_indices[query_idx]:
                    best_lists[query_idx].append((float(scores[query_idx, local_tok_idx]), vocab_start + int(local_tok_idx)))
        mmap_view.release()
        del mmap_view

        def clean_token(token_id: int) -> str:
            return model.vocab[token_id].replace("Ġ", " ").replace("Ċ", "↵").replace("ĉ", "⇥")

        sent_preds: dict[str, dict[str, list[dict]]] = {str(i): {} for i in range(len(pick_idx))}
        for query_idx, (pick_pos, check_layer) in enumerate(state_keys):
            candidates = sorted(best_lists[query_idx], reverse=True)
            words = []
            for logit_score, token_id in candidates:
                tok_text = clean_token(token_id)
                if tok_text.strip() or "↵" in tok_text:
                    words.append({"token": tok_text, "logit": round(logit_score, 1)})
                if len(words) >= 4:
                    break
            sent_preds[str(pick_pos)][str(check_layer)] = words

        offset = len(state_keys)
        for neuron_order, (layer_str, meta_idx) in enumerate(neuron_keys):
            candidates = sorted(best_lists[offset + neuron_order], reverse=True)
            pushed = []
            for _, token_id in candidates:
                tok_text = clean_token(token_id)
                if len(tok_text.strip()) >= 1 and all(ord(c) < 0xFFFD for c in tok_text):
                    pushed.append(tok_text)
                if len(pushed) >= 4:
                    break
            floor_data[layer_str][meta_idx]["pushed_words"] = pushed

    out = {
        "model_name": "Qwen 3.5 9B (.gguf local)",
        "total_floors": 32,
        "elevator_cables": 4096,
        "neurons_per_floor": 12288,
        "vocab_size": 248320,
        "sentences": [
            {
                "idx": i,
                "category": CORPUS[sent_i][0],
                "text": CORPUS[sent_i][1],
                "predictions": sent_preds[str(i)],
            }
            for i, sent_i in enumerate(pick_idx)
        ],
        "floors": layer_numbers,
        "floor_neurons": floor_data,
    }
    out_path = data_dir / "interactive_explorer_data.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
