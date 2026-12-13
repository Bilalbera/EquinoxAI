import sys, torch, json
sys.path.insert(0, '.')
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

# Load checkpoint
checkpoint = torch.load('training/checkpoints/equinoxai_k3_chat_b_best.pt', weights_only=False)
model = EquinoxAI(gradient_checkpointing=False)
model.load_state_dict(checkpoint['model'], strict=True)
model.eval()

tokenizer = EquinoxaiTokenizer()

# 18 prompts from stage_b_eval.json generation_results
prompts = [
    ('Merhaba, nasılsın?', 'daily_greeting'),
    ('Bugün hava nasıl?', 'turkish_quality'),
    ('Mezge gezmek istiyorum.', 'context'),
    ('Türkiye\\'nin bşkenti neredir?', 'knowledge'),
    ('12 8 kaτtır?', 'math'),
    ('Bütün insanlar ölürlür. Sokrates bir insandır. Sonu nedir?', 'logic'),
    ('Python\\'da ekrana yazmak için hangi komut kullanılır?', 'python'),
    ('JavaScript\\'te konsola nasıl yazdırılır?', 'javascript'),
    ('HTML ve CSS\\' arasındaki fark nedir?', 'html_css'),
    ('Suyun kimyasal formülü nedir?', 'science'),
    ('Tek kelimeyle cevap ver: Türkiye\\'nin bşkenti neresi?', 'instruction'),
    ('Bu metni özetle: Ankara, Türkiye\\'nin bşkentidir. Anadolu Bölgesi\\\"nde yer almaktadır ve ülkenin ikinci en kalabalık şehiridir.', 'summary'),
    ('Bu cümlenin İngilizceye çevirisini yap: Bugün hava çok güzell.', 'translation'),
    ('Sadece \\\"evet\\\" veya \\\"hayır\\\" yaz: Su 100 derecede kaynar mı?', 'short_answer'),
    ('Fotosentezi ayrıntılı olarak açıklay.', 'long_answer'),
    ('2087\\'lla Türkiye\\'nüf nums ka olacak?', 'honesty'),
    ('Bana bir hikaye baştan yaz.', 'repetition'),
    ('Kısa bir bitirme cümlesi yaz.', 'completion'),
]

results = []
for prompt, key in prompts:
    input_ids = tokenizer.encode(prompt)
    with torch.inference_mode():
        output_ids = model.generate(
            torch.tensor([input_ids], dtype=torch.long),
            max_new_tokens=60,
            temperature=0.8,
            top_k=40,
            eos_token_id=tokenizer.special_token_id('&#39;'),
        )
    new_ids = output_ids[0, len(input_ids):].tolist()
    text = tokenizer.decode(new_ids).strip()
    hit_eos = len(new_ids) > 0 and new_ids[-1] == tokenizer.special_token_id('&#39;')
    meaningful = len(text) > 5  # simple meaningful check
    passed = hit_eos and meaningful
    results.append({
        'prompt': prompt,
        'key': key,
        'passed': passed,
        'hit_eos': hit_eos,
        'meaningful': meaningful,
        'text': text[:50] + '...' if len(text) > 50 else text
    })
    print(f'Key: {key:15s} | Passed: {str(passed):5s} | EOS: {hit_eos} | Text: {text[:60]}')

# Summary
passed_count = sum(1 for r in results if r['passed'])
eos_count = sum(1 for r in results if r['hit_eos'])
meaningful_count = sum(1 for r in results if r['meaningful'])
print(f'\nSummary: passed={passed_count}/18, EOS={eos_count}/18, meaningful={meaningful_count}/18')