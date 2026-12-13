from tokenizer import EquinoxaiTokenizer
t = EquinoxaiTokenizer()
print('Tokenizer type:', type(t.tokenizer))
print('Vocab size:', t.tokenizer.get_vocab_size())
# Try .encode directly
print('encode(Kullanıcı):', t.encode('Kullanıcı'))
print('encode(EquinoxAI):', t.encode('EquinoxAI'))
print('encode(Kaynak:):', t.encode('Kaynak:'))
print('encode(Lisans:):', t.encode('Lisans:'))
print('encode(URL:):', t.encode('URL:'))
# Also check with the raw tokenizer
print('raw encode(Kullanıcı):', t.tokenizer.encode('Kullanıcı'))
print('raw encode(EquinoxAI):', t.tokenizer.encode('EquinoxAI'))
print('raw encode(Kaynak:):', t.tokenizer.encode('Kaynak:'))
print('raw encode(Lisans:):', t.tokenizer.encode('Lisans:'))
print('raw encode(URL:):', t.tokenizer.encode('URL:'))