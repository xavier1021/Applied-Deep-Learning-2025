import torch
from transformers import BitsAndBytesConfig

def get_prompt(instruction: str) -> str:
    '''Format the instruction as a prompt for LLM.'''
    return f"你是人工智慧助理，以下是用戶和人工智能助理之間的對話。你要對用戶的問題提供有用、安全、詳細和禮貌的回答。USER: {instruction} ASSISTANT:"
    # a = "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。你要對用戶的問題提供有用、安全、詳細和禮貌的回答。"
    # b = """USER: 翻譯成文言文：雅裏惱怒地說： 從前在福山田獵時，你誣陷獵官，現在又說這種話。答案： ASSISTANT: 雅裏怒曰： 昔畋於福山，卿誣獵官，今復有此言。
    # USER: 將下麵句子翻譯成文言文：而且姑侄與母子相比誰更親？ ASSISTANT: 且姑侄之與母子孰親？
    # USER: 後二年，移鄧州，又徙襄州。把這句話翻譯成文言文 ASSISTANT: 後二年，徙鄧州，又徙襄州。"""
    # c = """ USER: 辛未，命吳堅為左丞相兼樞密使，常楙參知政事。把這句話翻譯成現代文。 ASSISTANT: 初五，命令吳堅為左承相兼樞密使，常增為參知政事。
    # USER: 正月，甲子朔，鼕至，太後享通天宮；赦天下，改元。把這句話翻譯成現代文。 ASSISTANT: 聖曆元年正月，甲子朔，鼕至，太後在通天宮祭祀；大赦天下，更改年號。
    # USER: 翻譯成現代文：士匄請見，弗內。答案： ASSISTANT: 士匄請求進見，荀偃不接見。"""
    # d = f"USER: {instruction} ASSISTANT:"
    # if "文言文" in instruction:
    #     return a + b + d
    # else:
    #     return a + c + d

def get_bnb_config() -> BitsAndBytesConfig:
    '''Get the BitsAndBytesConfig.'''
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        load_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return bnb_config
