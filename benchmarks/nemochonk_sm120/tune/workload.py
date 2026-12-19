import json,time,urllib.request,traceback
MODEL='nemochonk-flash-422b-a24b-preview'
URL='http://127.0.0.1:18000'
def generate(job, barrier):
    msgs, codes, count = job
    body = {'model': MODEL, 'messages': msgs, 'max_tokens': 256, 'min_tokens': 256, 'ignore_eos': True, 'temperature': 0, 'seed': 42, 'reasoning_effort': 'low', 'stream': True, 'stream_options': {'include_usage': True}}
    req = urllib.request.Request(URL + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    barrier.wait()
    start = time.perf_counter()
    first = None
    usage = None
    done = False
    content = ''
    reasoning = ''
    fin = None
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:
            for line in r:
                line = line.decode().strip()
                if line == 'data: [DONE]':
                    done = True
                    break
                if not line.startswith('data: '):
                    continue
                obj = json.loads(line[6:])
                if 'error' in obj:
                    raise RuntimeError(obj['error'])
                if obj.get('usage'):
                    usage = obj['usage']
                for c in obj.get('choices', []):
                    delta = c.get('delta', {})
                    a = delta.get('content') or ''
                    b = delta.get('reasoning') or delta.get('reasoning_content') or ''
                    if (a or b) and first is None:
                        first = time.perf_counter()
                    content += a
                    reasoning += b
                    if c.get('finish_reason'):
                        fin = c['finish_reason']
        end = time.perf_counter()
        ttft = first - start if first else end - start
        tokens = usage['completion_tokens'] if usage else 0
        cached = ((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
        row = {'ok': done and tokens == 256, 'input_tokens': usage['prompt_tokens'] if usage else count, 'tokenize_count': count, 'output_tokens': tokens, 'cached_prompt_tokens': cached, 'ttft_s': ttft, 'latency_s': end - start, 'decode_tps': (tokens - 1) / max(end - (first or end), 0.001), 'end_to_end_tps': tokens / (end - start), 'start_clock': start, 'first_clock': first, 'end_clock': end, 'finish_reason': fin, 'codes': codes, 'codes_in_content': sum((v in content for v in codes.values())), 'codes_in_all_output': sum((v in content + reasoning for v in codes.values())), 'content': content, 'reasoning': reasoning}
        return row
    except Exception as e:
        return {'ok': False, 'input_tokens': count, 'error': repr(e), 'traceback': traceback.format_exc(), 'latency_s': time.perf_counter() - start, 'output_tokens': 0}
