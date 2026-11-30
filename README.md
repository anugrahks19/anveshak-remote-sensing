# Anveshak | Git Going

**Techfest IIT Bombay · Round 1 methodology**

Anugrah K S, Niveditha V S, and Dhiya Binoy

- [Read the 10-page review deck](Anveshak_Judge_Review.pdf) for the detector architecture, training and inference flow, held-out results, and three technical appendix slides.
- [Download the seven-slide methodology PowerPoint](Anveshak_Round_1_Methodology.pptx) for the Round 1 presentation.
- [Training and inference source](code/README.md) with setup and reproduction commands.
- [Selected checkpoint](artifacts/checkpoint.pth) and [Round 1 predictions](artifacts/predictions.csv).
- [Validation result](artifacts/validation_result.txt) and [run configuration](artifacts/config.json).

The approach uses one detector trained from scratch. It keeps localization fixed when adding new class rows and uses a separate proposal-quality score to flag possible unknown objects. Results in the deck come from released development data and a masked-class audit. The hidden-test OE-Score is unavailable.

Official submissions use the Techfest submission form and the team's Drive folder.
