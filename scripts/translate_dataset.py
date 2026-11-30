"""Traduz a coluna `instruction` do dataset Bitext (EN) para PT-BR usando argos-translate.

Usado uma unica vez pra gerar data/raw/tickets_pt.csv a partir do CSV
original da Bitext. Mantem os placeholders {{...}} intactos durante a
traducao, mascarando-os antes e restaurando depois.

Uso:
    uv run --python 3.11 --with argostranslate --with pandas --with "numpy<2" \
        python scripts/translate_dataset.py <csv_origem> <csv_destino>
"""

import re
import sys
import time

import pandas as pd
import argostranslate.package
import argostranslate.translate

PLACEHOLDER_RE = re.compile(r"\{\{[^}]*\}\}")


def mask(text):
    originals = []

    def repl(m):
        originals.append(m.group(0))
        return f" ZZPH{len(originals) - 1}ZZ "

    return PLACEHOLDER_RE.sub(repl, text), originals


def unmask(text, originals):
    for i, orig in enumerate(originals):
        text = re.sub(rf"ZZPH ?{i} ?ZZ", orig, text, flags=re.IGNORECASE)
    return text


def ensure_model():
    argostranslate.package.update_package_index()
    available = argostranslate.package.get_available_packages()
    pkg = next(p for p in available if p.from_code == "en" and p.to_code == "pt")
    path = pkg.download()
    argostranslate.package.install_from_path(path)


def main(csv_path, out_path, limit=None):
    ensure_model()
    installed = argostranslate.translate.get_installed_languages()
    en = next(l for l in installed if l.code == "en")
    pt = next(l for l in installed if l.code == "pt")
    translation = en.get_translation(pt)

    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit).copy()

    total = len(df)
    print(f"Traduzindo {total} linhas...", flush=True)

    translated = []
    start = time.time()
    for i, src in enumerate(df["instruction"].astype(str)):
        masked, originals = mask(src)
        tr = translation.translate(masked)
        tr = unmask(tr, originals)
        translated.append(tr)
        if (i + 1) % 500 == 0 or (i + 1) == total:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            remaining = (total - (i + 1)) / rate if rate > 0 else 0
            print(
                f"  {i + 1}/{total} ({100 * (i + 1) / total:.1f}%) "
                f"- {elapsed:.0f}s decorridos, ~{remaining:.0f}s restantes",
                flush=True,
            )

    df["instruction_en"] = df["instruction"]
    df["instruction_pt"] = translated
    out_cols = ["flags", "category", "intent", "instruction_en", "instruction_pt"]
    df[out_cols].to_csv(out_path, index=False)
    print(f"Salvo em {out_path}", flush=True)


if __name__ == "__main__":
    csv_path = sys.argv[1]
    out_path = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    main(csv_path, out_path, limit)
