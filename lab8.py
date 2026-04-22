from transformers import AutoModelForCausalLM, AutoTokenizer
from modelscope import snapshot_download

model_name = "Qwen/Qwen3-4B"
model_dir = snapshot_download(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype="auto",
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(model_dir)

file_path = 'ENG_article.txt'
with open(file_path, 'r', encoding='utf-8') as file:
    data = file.read().replace('\n', ' ')

print(f"Длина текста (символов): {len(data)}")
print(f"Количество слов: {len(data.split())}")

questions_list = [
    "In what year was the vanishing gradient problem identified?",
    "Who developed the method of vanishing derivative in 1891?",
    "Who proposed the chain rule of differentiation and in what year?"
]

universal_prompt_template = """You are a helpful assistant. 
Read the following article carefully and answer the question based strictly on the information provided in the text.
Provide your answer in Russian language.

Article:
{article}

Question: {question}

Answer:"""

for i in range(len(questions_list)):
    current_question = questions_list[i]

    user_content = universal_prompt_template.format(
        article=data,
        question=current_question
    )
    
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that reads articles and answers questions. "
                "Always answer in Russian language based strictly on the provided text."
            )
        },
        {
            "role": "user",
            "content": user_content
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,
    )

    generated_ids_ = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids_, skip_special_tokens=True)[0]
    print(f"\n{'='*60}")
    print(f"Вопрос {i + 1}: {current_question}")
    print(f"Ответ: {response}")
    print(f"{'='*60}")