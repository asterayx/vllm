"""Check usage reporting for cold and reused prompts on the local gateway."""
import json
import urllib.request
import uuid

model = "nemochonk-flash-422b-a24b-preview"
text = str(uuid.uuid4()) + "\n" + "Read this sample and answer yes. " * 520


def check(stream):
    payload = dict(model=model, messages=[dict(role="user", content=text)],
                   stream=stream, temperature=0, max_tokens=4)
    if stream:
        payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        if stream:
            chunks = [json.loads(line[6:]) for line in response
                      if line.startswith(b"data: {")]
            usage = chunks[-1]["usage"]
        else:
            usage = json.load(response)["usage"]
    print("stream", stream, usage)
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    assert 0 <= cached <= usage["prompt_tokens"]
    return cached


if __name__ == "__main__":
    cold = check(False)
    assert check(False) > cold
    assert check(True) > cold
