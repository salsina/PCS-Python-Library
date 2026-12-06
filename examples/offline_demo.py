"""Runs without an API key: a toy "model" stands in for an LLM, so you can see what PCS does.

    python examples/offline_demo.py

The toy model answers line 11 (the sign check) whenever it sees the function exactly as written, but finds the real
flaw (the multiplication) on every rewritten version -- the paper's motivating example in miniature. Self-consistency would report
full confidence in line 11; PCS does not.
"""
from pcs_annotator import PCS
from pcs_annotator.backends import FunctionBackend
from pcs_annotator.tasks import BugLocalization
from pcs_annotator.transforms import numbered

FUNC = """void helper_0()
{
    int64_t data;
    data = 0LL;
    if(globalReturnsTrue())
    {
        fscanf (stdin, "%" SCNd64, &data);
    }
    if(globalReturnsTrue())
    {
        if(data < 0)
        {
            int64_t result = data * 2;
            printLongLongLine(result);
        }
    }
}"""


def toy_model(messages):
    prompt = messages[-1]["content"]
    target = "data < 0" if numbered(FUNC) in prompt else "* 2"     # fooled only by the exact original text
    for line in prompt.splitlines():
        if "|" in line and target in line:
            return f"<line>{line.split('|')[0].strip()}</line>"
    return "I am not sure."


pcs = PCS(BugLocalization(), FunctionBackend(toy_model, name="toy"))
r = pcs.predict(FUNC)
print(f"prediction: line {r.prediction}   confidence: {r.confidence:.2f}   (self-consistency would say 1.00)")
print("answer per version (mapped to the original lines):")
for version, line in r.answers["toy"].items():
    print(f"  {version:22s} {line}")
print("scores of all voted lines:", {k: round(v, 2) for k, v in r.scores.items()})
print("(versions that a relation leaves unchanged repeat the original's answer, as in the paper's Figure 1)")
