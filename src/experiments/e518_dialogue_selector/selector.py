"""Optional submission hook for a frozen candidate pool and public dialogue history."""
from evidence import contrast, explicit_request, prompt
from score518 import H, swap


def select(ds, db, did, history, prior_sql, incumbent, challenger, vote_margin, choose):
    """Caller supplies e498's top-two representatives, with the incumbent first."""
    if not prior_sql or len(history)<2 or not challenger:
        return incumbent
    card = contrast(ds,db,history,[incumbent,challenger],vote_margin)
    if not card or not card['execution_available']:
        return incumbent
    row = dict(card,ds=ds,db=db,did=did,tid=len(history)-1,sql=incumbent)
    return challenger if choose(row,prior_sql) else incumbent


def natural_choice(row, prior):
    from natural import judge
    return bool(row['nl'] and explicit_request(row) and judge(prompt(row,prior,False,True))=='B'
                and judge(prompt(row,prior,True,True))=='A')


def lora_choice(model, tokenizer, threshold):
    """Pass the Qwen3 causal LM with the exported PEFT adapter already attached."""
    import torch
    if threshold=='abstain':
        return lambda row,prior: False
    model.eval()
    ids = [tokenizer.encode(c,add_special_tokens=False)[0] for c in 'AB']
    @torch.inference_mode()
    def choose(row,prior):
        order = swap(row)
        text = prompt(row,prior,order)
        tokens = tokenizer.apply_chat_template([dict(role='user',content=text)],enable_thinking=False,
                     add_generation_prompt=True,return_tensors='pt',return_dict=True).to(model.device)
        logits = model(**tokens,logits_to_keep=1,use_cache=False).logits[0,-1,ids].float()
        delta = (logits[1]-logits[0]).item()
        return (-delta if order else delta)>threshold
    return choose
