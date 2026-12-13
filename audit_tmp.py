import sys
sys.path.insert(0, '.')
sys.path.append('training')
from tokenizer import EquinoxaiTokenizer
t = EquinoxaiTokenizer()
print('vocab_size:', t.tokenizer.get_vocab_size())
print('pad_id:', t.special_token_id('»'))
print('bos_id:', t.special_token_id('«'))
print('eos_id:', t.special_token_id(' '))
import json
cfg = json.load(open('tokenizer/tokenizer_config.json'))
print('config eos_token:', repr(cfg.get('eos_token')))
from chat_format import eos_token_id
print('eos_token_id():', eos_token_id(t))
"