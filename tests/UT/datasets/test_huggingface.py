import unittest
from unittest.mock import patch, sentinel

from ais_bench.benchmark.datasets.huggingface import HFDataset


MODULE = 'ais_bench.benchmark.datasets.huggingface'


class TestHFDataset(unittest.TestCase):

    def test_load_resolves_data_files_and_passes_kwargs(self):
        with patch(f'{MODULE}.get_data_path',
                   return_value='/resolved/data.json') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=sentinel.dataset) as mock_load_dataset:
            result = HFDataset.load(path='json', data_files='data.json', split='train')

        mock_get_path.assert_called_once_with('data.json', local_mode=True)
        mock_load_dataset.assert_called_once_with(
            path='json', data_files='/resolved/data.json', split='train')
        self.assertIs(result, sentinel.dataset)

    def test_load_without_data_files_does_not_resolve_path(self):
        with patch(f'{MODULE}.get_data_path') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=sentinel.dataset) as mock_load_dataset:
            result = HFDataset.load(path='json', split='train')

        mock_get_path.assert_not_called()
        mock_load_dataset.assert_called_once_with(path='json', split='train')
        self.assertIs(result, sentinel.dataset)


if __name__ == '__main__':
    unittest.main()
