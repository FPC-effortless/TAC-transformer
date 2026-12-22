import unittest

import torch
import torch.nn.functional as F

from tac_transformer import TACConfig, TACTransformerLM, WSUASequenceMixer


class WSUASequenceMixerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.config = TACConfig(
            vocab_size=32,
            d_model=32,
            n_heads=4,
            n_layers=1,
            n_programs=4,
            max_seq_len=16,
            sequence_mixer_type="wsua",
            wsua_timescales=(13.35, 128.0, 2048.0, 32768.0),
            program_residual_scale=0.0,
            beta=0.0,
            dropout=0.0,
        )
        self.mixer = WSUASequenceMixer(self.config).eval()

    def test_causal_prefix_is_independent_of_future_tokens(self):
        base = torch.randn(2, 9, 32)
        changed_future = base.clone()
        changed_future[:, 6:, :] = torch.randn_like(changed_future[:, 6:, :])

        base_output, _, _ = self.mixer(base)
        changed_output, _, _ = self.mixer(changed_future)

        self.assertTrue(
            torch.allclose(base_output[:, :6], changed_output[:, :6], atol=1e-6, rtol=1e-5)
        )

    def test_full_sequence_equals_streamed_chunks_and_restored_state(self):
        values = torch.randn(2, 11, 32)

        full_output, full_state, _ = self.mixer(values)
        first_output, first_state, _ = self.mixer(values[:, :4])
        second_output, second_state, _ = self.mixer(
            values[:, 4:],
            previous_synapses=first_state,
        )

        streamed_output = torch.cat([first_output, second_output], dim=1)
        self.assertTrue(
            torch.allclose(full_output, streamed_output, atol=2e-6, rtol=1e-5)
        )
        self.assertTrue(
            torch.allclose(full_state, second_state, atol=2e-6, rtol=1e-5)
        )

    def test_erase_write_and_retention_paths_receive_gradients(self):
        values = torch.randn(2, 8, 32, requires_grad=True)
        output, state, _ = self.mixer(values)
        loss = output.square().mean() + state.square().mean()
        loss.backward()

        gate_grad = self.mixer.gate_proj.bias.grad.view(4, 4, 2)
        self.assertGreater(float(gate_grad[..., 0].abs().sum()), 0.0)
        self.assertGreater(float(gate_grad[..., 1].abs().sum()), 0.0)
        self.assertIsNotNone(self.mixer.retention_logits.grad)
        self.assertGreater(float(self.mixer.retention_logits.grad.abs().sum()), 0.0)
        self.assertGreater(float(self.mixer.erase_proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(self.mixer.value_proj.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(self.mixer.relation_proj.weight.grad)
        self.assertGreater(float(self.mixer.relation_proj.weight.grad.abs().sum()), 0.0)

    def test_update_disabled_preserves_carried_state_exactly(self):
        _, state, _ = self.mixer(torch.randn(2, 5, 32))
        _, unchanged, _ = self.mixer(
            torch.randn(2, 3, 32),
            previous_synapses=state,
            update_state=False,
        )
        self.assertTrue(torch.equal(state, unchanged))

    def _deterministic_memory_mixer(self, relational: bool):
        config = TACConfig(
            vocab_size=16,
            d_model=8,
            n_heads=1,
            n_layers=1,
            n_programs=2,
            max_seq_len=8,
            sequence_mixer_type="wsua",
            dropout=0.0,
        )
        mixer = WSUASequenceMixer(config).eval()
        with torch.no_grad():
            mixer.query_write_proj.weight.zero_()
            mixer.query_write_proj.weight[:4, :4].copy_(torch.eye(4))
            mixer.value_proj.weight.zero_()
            mixer.value_proj.weight[4:, 4:].copy_(torch.eye(4))
            mixer.erase_proj.weight.copy_(mixer.query_write_proj.weight)
            mixer.relation_proj.weight.zero_()
            if relational:
                # Retrieved value channel 4 becomes the second-hop key channel 1.
                mixer.relation_proj.weight[1, 4] = 1.0
            mixer.out_proj.weight.copy_(torch.eye(8))
            mixer.gate_proj.weight.zero_()
            gate_bias = mixer.gate_proj.bias.view(1, 4, 2)
            gate_bias[..., 0].fill_(-30.0)
            gate_bias[..., 1].fill_(30.0)
            mixer.timescale_logits.zero_()
            # Isolate address/recall behavior from retention decay in this fixture.
            mixer.retention_logits.fill_(20.0)
            mixer.hop_gamma_logits.fill_(20.0 if relational else -30.0)
            mixer.hop2_gate_logits.fill_(20.0 if relational else -30.0)
        return mixer

    def test_direct_associative_key_value_recall(self):
        mixer = self._deterministic_memory_mixer(relational=False)
        stored = torch.tensor(
            [[
                [1.0, 0, 0, 0, 1.0, 0, 0, 0],
                [0, 1.0, 0, 0, 0, 1.0, 0, 0],
            ]]
        )
        _, state, _ = mixer(stored)
        query = torch.tensor([[[1.0, 0, 0, 0, 0, 0, 0, 0]]])
        recalled, _, _ = mixer(query, previous_synapses=state, update_state=False)

        self.assertAlmostEqual(float(recalled[0, 0, 4]), 1.0, places=4)
        self.assertAlmostEqual(float(recalled[0, 0, 5]), 0.0, places=4)

    def test_bounded_second_hop_follows_retrieved_relation(self):
        mixer = self._deterministic_memory_mixer(relational=True)
        stored = torch.tensor(
            [[
                [1.0, 0, 0, 0, 1.0, 0, 0, 0],
                [0, 1.0, 0, 0, 0, 1.0, 0, 0],
            ]]
        )
        _, state, _ = mixer(stored)
        query = torch.tensor([[[1.0, 0, 0, 0, 0, 0, 0, 0]]])
        recalled, _, _ = mixer(query, previous_synapses=state, update_state=False)

        self.assertGreater(float(recalled[0, 0, 5]), 0.6)
        self.assertGreater(float(recalled[0, 0, 4]), 1.0)

    def test_rejects_noncausal_or_invalid_timescales(self):
        with self.assertRaises(ValueError):
            WSUASequenceMixer(
                TACConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=4,
                    causal=False,
                )
            )
        with self.assertRaises(ValueError):
            WSUASequenceMixer(
                TACConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=4,
                    wsua_timescales=(128.0, 13.35),
                )
            )

    def test_tac_model_integrates_and_carries_synaptic_state(self):
        model = TACTransformerLM(self.config)
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])
        output = model(input_ids)

        self.assertEqual(output.logits.shape, (2, 6, 32))
        self.assertEqual(len(output.identity_states), 1)
        self.assertEqual(
            tuple(output.identity_states[0].wsua_synapses.shape),
            (2, 4, 4, 8, 8),
        )
        loss = F.cross_entropy(output.logits.reshape(-1, 32), input_ids.reshape(-1))
        loss.backward()
        self.assertIsNotNone(model.blocks[0].state_mixer.query_write_proj.weight.grad)
        self.assertGreater(
            float(model.blocks[0].state_mixer.query_write_proj.weight.grad.abs().sum()),
            0.0,
        )

    def test_tac_model_prefix_logits_are_causal(self):
        model = TACTransformerLM(self.config).eval()
        base = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
        changed_future = torch.tensor([[1, 2, 3, 4, 5, 17, 18]])

        base_logits = model(base).logits[:, :5, :]
        changed_logits = model(changed_future).logits[:, :5, :]
        self.assertTrue(
            torch.allclose(base_logits, changed_logits, atol=1e-6, rtol=1e-5)
        )


if __name__ == "__main__":
    unittest.main()
