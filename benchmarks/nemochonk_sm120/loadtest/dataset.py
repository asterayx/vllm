import json,urllib.request,uuid,random,hashlib
MODEL='nemochonk-flash-422b-a24b-preview'
URL='http://127.0.0.1:18000'
def post(path, body, timeout=90):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def make_prompt(target):
    nonce = uuid.uuid4().hex
    seed = int(nonce[:8], 16)
    codes = {k: hashlib.sha256((nonce + k).encode()).hexdigest()[:10] for k in ['start_code', 'middle_code', 'end_code']}

    def build(n):
        rng = random.Random(seed)
        lines = []
        for i in range(n):
            lines.append(f"record={i:06d} service=worker-{rng.randrange(64)} route=/api/jobs latency_ms={rng.randrange(1, 2000)} cache={('hit' if rng.randrange(2) else 'miss')} status={rng.choice([200, 200, 200, 429, 503])} note=retry budget and queue depth reviewed for reliable execution.\n")
        for frac, key in [(0.12, 'start_code'), (0.5, 'middle_code'), (0.88, 'end_code')]:
            lines.insert(int(n * frac), f'AUDIT CHECKPOINT {key}={codes[key]}\n')
        return 'Unique audit batch ' + nonce + '\nAnalyze this synthetic operations log.\n<log>\n' + ''.join(lines) + '</log>\nFirst return the three AUDIT CHECKPOINT values as a JSON object with keys start_code, middle_code, end_code. Then explain patterns in the log and a robust method for analyzing it, in at least 600 words. Keep internal reasoning brief and put the JSON at the start of your final answer.'
    n = max(5, target // 55)
    for _ in range(7):
        text = build(n)
        msgs = [{'role': 'user', 'content': text}]
        tok = post('/tokenize', {'model': MODEL, 'messages': msgs, 'reasoning_effort': 'low'})
        count = tok.get('count', len(tok.get('tokens', [])))
        if abs(count - target) <= max(64, target * 0.004):
            return (msgs, codes, count)
        n = max(5, round(n * target / count))
    return (msgs, codes, count)
