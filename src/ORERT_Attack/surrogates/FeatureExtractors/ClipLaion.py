from .Base import BaseFeatureExtractor


class ClipLaionFeatureExtractor(BaseFeatureExtractor):
    # FOA asks for 'laion/CLIP-ViT-G-14-laion2B-s12B-b42K'; the frozen snapshot is the g-14 repo (ALIASES resolves it).
    REPO = 'laion/CLIP-ViT-G-14-laion2B-s12B-b42K'
    ALIASES = {'laion/CLIP-ViT-G-14-laion2B-s12B-b42K': 'laion/CLIP-ViT-g-14-laion2B-s12B-b42K'}
    REVISION = '4b0305adc6802b2632e11cbe6606a9bdd43d35c9'
    FILES = {
        'model.safetensors': '384d67c1233d709ed1901bfca2ca1ed014f7cb5740e84a7bc4b964b42c131b08',
        'config.json': '6c4264ba545a6e70ef78dfda24d975e7035dc2481387da603b3f2e53c36bad47',
        'merges.txt': '9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a',
        'preprocessor_config.json': '910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd',
        'special_tokens_map.json': 'f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf',
        'tokenizer_config.json': 'e19f34ef773563fb695f96cfcae1e4c7b112ab6ad532f6962061df5242d924f0',
        'tokenizer.json': 'b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842',
        'vocab.json': '5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363'}
