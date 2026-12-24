import json
import tempfile
import unittest
from pathlib import Path

from experiment import inputs, prompts_for, read
from report import highlight, render


class ExperimentTests(unittest.TestCase):
    def test_hparams(self):
        cfg, _, _ = inputs()
        for method, path in cfg["hparams"].items():
            expected = read(f"hparams/{method}/Llama3-8B.json")
            expected.update(model_name="Qwen/Qwen2.5-7B-Instruct",
                            v_loss_layer=27, mom2_dataset="wikitext-2-raw-v1")
            self.assertEqual(read(path), expected)

    def test_highlight(self):
        fact = dict(o_old="Russia", o_new="South Korea",
                    multihop_o_old="Paris", multihop_o_new="Seoul")
        self.assertEqual(highlight("<Russian> RUSSIA South Korea Seoul", fact, "cot"),
                         '&lt;Russian&gt; <mark class="old">RUSSIA</mark> '
                         '<mark class="new">South Korea</mark> <mark class="new hop">Seoul</mark>')
        self.assertEqual(highlight("Paris", fact, "longform"), "Paris")

    def test_report(self):
        cfg, templates, facts = inputs()
        rows = []
        for fact in facts:
            prompts = prompts_for(fact, templates)
            self.assertEqual("cot" in prompts, fact["source"] == "mquake")
            responses = {k: {"text": "<test>", "tokens": 1} for k in prompts}
            rows.append(dict(fact=fact, prompts=prompts, before=responses,
                             after={"MEMIT": responses, "AlphaEdit": responses}))
        with tempfile.TemporaryDirectory() as tmp:
            render({"config": cfg, "results": rows}, tmp + "/report")
            html = Path(tmp, "report.html").read_text()
            self.assertEqual(html.count("&lt;test&gt;"), 300)
            self.assertEqual(html.count('data-kind="cot"'), 10)

    @unittest.skipUnless(Path("qwen_results.json").exists(), "Full GPU run pending")
    def test_saved_results(self):
        data = json.loads(Path("qwen_results.json").read_text())
        cfg, templates, facts = inputs()
        self.assertEqual(data["config"], cfg)
        self.assertEqual([r["fact"] for r in data["results"]], facts)
        for row in data["results"]:
            prompts = prompts_for(row["fact"], templates)
            self.assertEqual(row["prompts"], prompts)
            self.assertEqual(set(row["after"]), {"MEMIT", "AlphaEdit"})
            for outputs in [row["before"], *row["after"].values()]:
                self.assertEqual(outputs.keys(), prompts.keys())
                for kind, item in outputs.items():
                    self.assertIsInstance(item["text"], str)
                    self.assertTrue(0 < item["tokens"] <= cfg["evaluation"]["max_new_tokens"][kind])
