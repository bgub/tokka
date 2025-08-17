#!/bin/bash

# HuggingFace to MosaicML Streaming Dataset Converter
# Focused selection: 40 human languages + 10 programming languages

# Basic FineWeb dataset (English)
echo "🚀 Converting FineWeb sample dataset (English)..."
uv run convert-hf --dataset HuggingFaceFW/fineweb --subsets sample-10BT --target-column text --output mds_datasets/fineweb

# Top 40 Human Languages - Diverse selection covering major language families
echo "🚀 Converting FineWeb-2: Top 40 Human Languages..."
uv run convert-hf --dataset HuggingFaceFW/fineweb-2 \
  --subsets rus_Cyrl,cmn_Hani,deu_Latn,jpn_Jpan,spa_Latn,fra_Latn,ita_Latn,por_Latn,pol_Latn,nld_Latn,ind_Latn,tur_Latn,ces_Latn,kor_Hang,arb_Arab,hun_Latn,fas_Arab,ron_Latn,vie_Latn,ukr_Cyrl,nob_Latn,tha_Thai,ell_Grek,swe_Latn,dan_Latn,fin_Latn,bul_Cyrl,hin_Deva,ben_Beng,heb_Hebr,tam_Taml,kat_Geor,kaz_Cyrl,urd_Arab,mar_Deva,mal_Mlym,tel_Telu,kan_Knda,mya_Mymr,swh_Latn \
  --target-column text --output mds_datasets/fineweb-2

# Top 10 Programming Languages
echo "🚀 Converting StarCoder: Top 10 Programming Languages..."
uv run convert-hf --dataset bigcode/starcoderdata \
  --data-dirs python,javascript,java,c,cpp,typescript,go,rust,html,css \
  --target-column content --output mds_datasets/starcoderdata

echo "✅ Dataset conversion completed!"
echo "📁 Check the following directories for converted datasets:"
echo "   • ./mds_datasets/fineweb/ - English web data (FineWeb sample-10BT)"
echo "   • ./mds_datasets/fineweb-2/ - 40 diverse human languages"
echo "   • ./mds_datasets/starcoderdata/ - 10 popular programming languages"
echo ""
echo "🌍 Human Languages (40 total):"
echo "   • European: Russian, German, Spanish, French, Italian, Portuguese, Polish, Dutch, Turkish, Czech, Hungarian, Romanian, Ukrainian, Norwegian, Greek, Swedish, Danish, Finnish, Bulgarian, Hebrew"
echo "   • Asian: Chinese (Mandarin), Japanese, Korean, Vietnamese, Thai, Hindi, Bengali, Tamil, Malayalam, Telugu, Kannada, Persian, Urdu, Marathi, Burmese"
echo "   • Other: Arabic, Georgian, Kazakh, Swahili"
echo ""
echo "💻 Programming Languages (10 total):"
echo "   • Web: Python, JavaScript, TypeScript, HTML, CSS"
echo "   • Systems: Java, C, C++, Go, Rust"
echo ""
echo "📊 This focused selection provides excellent multilingual coverage while keeping"
echo "    dataset size manageable for training and experimentation."
