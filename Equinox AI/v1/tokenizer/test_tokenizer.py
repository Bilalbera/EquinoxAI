from tokenizer import EquinoxaiTokenizer

tokenizer = EquinoxaiTokenizer()

text = "def hello_world(): print('Hello BilalAI')"

ids = tokenizer.encode(text)
decoded = tokenizer.decode(ids)

print("Token IDs:", ids)
print("Decoded:", decoded)
print("Vocabulary:", tokenizer.tokenizer.get_vocab_size())
print("Başarılı:", decoded == text)