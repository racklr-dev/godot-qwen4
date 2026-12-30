import json,urllib.request
ps=json.load(open("/home/stryx/godot-qwen4/bench/eval_instructions.json"))[:5]
def gen(m,p):
    url="http://localhost:8081/v1/completions" if m=="qwen4" else "http://localhost:8084/v1/completions"
    b=json.dumps({"model":m,"prompt":p,"stream":False,"max_tokens":96}).encode()
    r=urllib.request.Request(url,b,{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=180))["choices"][0]["text"][:200]
for p in ps:
    print("PROMPT:",p); print("BASE:",gen("qwen4",p)); print("FT  :",gen("qwen4-ft",p)); print("---")
