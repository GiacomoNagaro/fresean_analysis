"""Print text outputs and dump images of an executed notebook (for checking results)."""
import sys, json, base64, os
nb = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
for ci, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    for k, o in enumerate(c.get("outputs", [])):
        if o.get("output_type") == "stream":
            print(f"[cell {ci}]", "".join(o["text"])[:3000])
        elif o.get("output_type") == "error":
            print(f"[cell {ci}] ERROR", o["ename"], o["evalue"])
        if "data" in o:
            if "image/png" in o["data"]:
                fn = f"{out}/cell{ci:02d}_{k}.png"
                open(fn, "wb").write(base64.b64decode(o["data"]["image/png"])); print(f"[cell {ci}] image -> {fn}")
            elif "text/plain" in o["data"]:
                print(f"[cell {ci}]", "".join(o["data"]["text/plain"])[:1000])
