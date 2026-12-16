import hashlib
from pathlib import Path
import re
import sys

source, target = map(Path, sys.argv[1:])
model = (source / "model_rf_time_convert.c").read_bytes()
text = model.decode("ascii")
number = r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
token = re.compile(
    rf"if \(input\[(\d+)\] <= ({number})\) \{{"
    rf"|memcpy\(var(\d+), \(float\[\]\)\{{({number}), ({number})\}}, 2 \* sizeof\(float\)\);"
    r"|\} else \{|\}"
)
nodes, roots = [], []
trees = list(re.finditer(r"void node_(\d+)\(float\* input\) \{(.*?)^\}", text, re.M | re.S))
assert len(trees) == 80
for i, tree in enumerate(trees):
    assert int(tree[1]) == i
    body = tree[2]
    assert not token.sub("", body).strip()
    terms = iter(token.finditer(body))

    def parse():
        term = next(terms)
        slot = len(nodes)
        if term[1] is None:
            assert int(term[3]) == 80+i
            nodes.append((term[5], 0, 0))
        else:
            feature = int(term[1])
            assert 0 <= feature < 132
            nodes.append(None)
            parse()
            jump = len(nodes) - slot
            assert next(terms)[0] == "} else {" and jump < 65536
            parse()
            assert next(terms)[0] == "}"
            nodes[slot] = (term[2], feature, jump)

    roots.append(len(nodes))
    parse()
    assert next(terms, None) is None
hpf = (source / "hpfilter.c").read_text()
taps = re.search(r"filter_taps\[HIGHPASSFILTER_TAP_NUM\] = \{([^}]+)\}", hpf)[1]
assert len(re.findall(number,taps)) == 113
with (target / "rf_data.inc").open("w", newline="\n") as f:
    print("// Generated from model_rf_time_convert.c, SHA256", hashlib.sha256(model).hexdigest(), file=f)
    print("constexpr Node nodes[] = {", file=f)
    for value, feature, jump in nodes:
        print(f"    {{{value}, {feature}, {jump}}},", file=f)
    print("};\nconstexpr unsigned roots[] = {" + ", ".join(map(str,roots)) + "};", file=f)
    print("constexpr float hp_taps[] = {", file=f)
    for tap in re.findall(number,taps):
        print(f"    {tap}f,", file=f)
    print("};", file=f)
print(f"{len(roots)} trees, {len(nodes)} nodes, 113 FIR taps")
