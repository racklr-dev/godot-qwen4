#!/usr/bin/env python3
"""Convert the blender-bpy-scripts chat dataset to the finetune instruction/output
format.

Source: naazimsnh02/blender-bpy-scripts train.jsonl — chat messages
  [system: blender bpy context, user: task, assistant: bpy script].
Output: JSONL of {instruction, input, output} where
  instruction = system context + user task (the blender scripting prompt),
  output      = the assistant bpy script (code fences stripped).

This is data preparation (auxiliary); the finetune backend is qlora_finetune.py.
Usage: python3 convert_blender.py <in.jsonl> <out.jsonl> [limit]
"""
import json, sys, re

def strip_fences(s):
    s = s.strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*)\n```$", s, re.DOTALL)
    return m.group(1) if m else s

def convert(rec):
    msgs = rec.get("messages", [])
    sys_c = next((m["content"] for m in msgs if m.get("role") == "system"), "")
    user_c = next((m["content"] for m in msgs if m.get("role") == "user"), "")
    asst_c = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
    if not asst_c:
        return None
    instruction = (sys_c + "\n\n" + user_c).strip() if sys_c else user_c
    return {"instruction": instruction, "input": "", "output": strip_fences(asst_c)}

def main():
    inp, outp = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    n = kept = 0
    with open(inp, encoding="utf-8") as fi, open(outp, "w", encoding="utf-8") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            n += 1
            if limit and kept >= limit:
                break
            try:
                rec = json.loads(line)
            except Exception:
                continue
            c = convert(rec)
            if c and c["output"]:
                fo.write(json.dumps(c) + "\n")
                kept += 1
    print(f"converted {kept}/{n} records -> {outp}")

if __name__ == "__main__":
    main()