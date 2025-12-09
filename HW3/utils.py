from typing import List
import re

def get_inference_system_prompt() -> str:
    """Get system prompt for generation"""
    prompt = (
        "You are a precise QA assistant.\n"
        "Answer ONLY using the provided context.\n"
        "Do not repeat the instructions or context.\n"
        "If the answer is not in the context, return exactly: final_answer: CANNOTANSWER\n"
        "Output exactly ONE line starting with: final_answer:"
    )
    return prompt

def get_inference_user_prompt(query: str, context_list: List[str]) -> str:
    """Create the user prompt for generation given a query and a list of context passages."""
    
    # Format contexts with clear indexing
    ctx = "\n\n".join([f"[CTX {i+1}]\n{c}" for i, c in enumerate(context_list)])
    
    prompt = (
        f"Question: {query}\n\n"
        f"Context passages:\n{ctx}\n\n"
        "Instructions:\n"
        "1) Use only the context to answer.\n"
        "2) Copy the shortest exact phrase from context (3-15 words preferred).\n"
        "3) Do NOT output 'system', 'user', 'assistant', or repeat the context.\n"
        "4) Output MUST be exactly one line. No extra text.\n"
        "5) If answer not found, write: final_answer: CANNOTANSWER\n"
        "\n"
        "Write the single line below (nothing else):\n"
        "final_answer: "
    )
    
    return prompt

def parse_generated_answer(pred_ans: str) -> str:
    """Extract the actual answer from the model's generated text."""
    
    # Extract content after "final_answer:"
    if "final_answer:" in pred_ans.lower():
        # Case insensitive split
        parts = re.split(r'final_answer:\s*', pred_ans, flags=re.IGNORECASE)
        if len(parts) > 1:
            pred_ans = parts[-1].strip()
    
    # Remove any remaining "final_answer:" prefix
    pred_ans = re.sub(r'^final_answer:\s*', '', pred_ans, flags=re.IGNORECASE).strip()
    
    # Stop at newline or line break (take only first line)
    if '\n' in pred_ans:
        pred_ans = pred_ans.split('\n')[0].strip()
    
    # Remove common verbose patterns
    patterns_to_remove = [
        r'^(Based on|According to|The context states|From the context)[:\s,]+',
        r'^(that\s+)?',
    ]
    
    for pattern in patterns_to_remove:
        pred_ans = re.sub(pattern, '', pred_ans, flags=re.IGNORECASE)
    
    # Remove quotes
    pred_ans = pred_ans.strip()
    while (pred_ans.startswith('"') and pred_ans.endswith('"')) or \
          (pred_ans.startswith("'") and pred_ans.endswith("'")):
        pred_ans = pred_ans[1:-1].strip()
    
    # Remove trailing punctuation artifacts
    pred_ans = pred_ans.rstrip('.,;:')
    
    # If still very long, take first sentence (but not too aggressively)
    if len(pred_ans) > 150:
        # Find first sentence boundary
        match = re.search(r'^[^.!?]+[.!?]', pred_ans)
        if match and len(match.group(0)) > 30:
            pred_ans = match.group(0).strip()
    
    return pred_ans.strip()