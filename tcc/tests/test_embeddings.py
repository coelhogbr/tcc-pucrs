"""Testes da escolha de dispositivo do embedder (`tcc_rag.embeddings`).

O mesmo código roda no notebook, sem GPU, e no desktop, com uma: o dispositivo
sai da disponibilidade do CUDA, a menos que alguém mande explicitamente.
Sem torch: a disponibilidade entra como argumento.
"""

import unittest

from tcc_rag.embeddings import pick_device


class PickDeviceTest(unittest.TestCase):
    def test_uses_cuda_when_available(self):
        self.assertEqual(pick_device(None, cuda_available=True), "cuda")

    def test_falls_back_to_cpu_without_cuda(self):
        self.assertEqual(pick_device(None, cuda_available=False), "cpu")

    def test_an_explicit_override_wins_over_availability(self):
        self.assertEqual(pick_device("cpu", cuda_available=True), "cpu")

    def test_an_empty_override_means_automatic(self):
        self.assertEqual(pick_device("", cuda_available=True), "cuda")

    def test_asking_for_cuda_without_it_is_an_error(self):
        # Sem isso, o torch só reclama no primeiro encode, longe da configuração.
        with self.assertRaises(ValueError):
            pick_device("cuda", cuda_available=False)


if __name__ == "__main__":
    unittest.main()
