"""Bibliography cited from the equations in the code.

`CONSENSUS` marks entries whose title/authors/venue were retrieved through the
Consensus scientific-literature index during development (20 Dec 2026).
`BOOK`/`CLASSIC` entries are standard references cited from the authors' knowledge;
check page numbers before quoting them in a publication.
"""
from __future__ import annotations

REFS: dict[str, dict[str, str]] = {
    "DIACONIS2007": dict(src="CONSENSUS", cite="Diaconis, P., Holmes, S., Montgomery, R. (2007). Dynamical Bias in the Coin Toss. SIAM Review 49(2), 211-235."),
    "KELLER1986": dict(src="CLASSIC", cite="Keller, J. B. (1986). The probability of heads. American Mathematical Monthly 93(3), 191-197."),
    "STRZALKO2008": dict(src="CONSENSUS", cite="Strzalko, J., Grabski, J., Stefanski, A., Perlikowski, P., Kapitaniak, T. (2008). Dynamics of coin tossing is predictable. Physics Reports 469, 59-92."),
    "STRZALKO2010": dict(src="BOOK", cite="Strzalko, J., Grabski, J., Stefanski, A., Perlikowski, P., Kapitaniak, T. (2010). Dynamics of Gambling: Origins of Randomness in Mechanical Systems. Lecture Notes in Physics 792, Springer."),
    "BARTOS2025": dict(src="CONSENSUS", cite="Bartos, F. et al. (2025). Fair Coins Tend to Land on the Same Side They Started: Evidence from 350,757 Flips. J. Am. Stat. Assoc."),
    "KAPITANIAK2012": dict(src="CONSENSUS", cite="Kapitaniak, M., Strzalko, J., Grabski, J., Kapitaniak, T. (2012). The three-dimensional dynamics of the die throw. Chaos 22, 047504."),
    "NAGLER2008": dict(src="CONSENSUS", cite="Nagler, J., Richter, P. (2008). How random is dice tossing? Physical Review E 78, 036207."),
    "DIMITRIADIS2016": dict(src="CONSENSUS", cite="Dimitriadis, P. et al. (2016). Predictability in dice motion: how does it differ from hydro-meteorological processes? Hydrological Sciences Journal."),
    "GOLDSTEIN2002": dict(src="BOOK", cite="Goldstein, H., Poole, C., Safko, J. (2002). Classical Mechanics, 3rd ed. Addison-Wesley. (Euler's equations, ch. 5; impulse at contact, ch. 5)"),
    "LANDAU1976": dict(src="BOOK", cite="Landau, L. D., Lifshitz, E. M. (1976). Mechanics, 3rd ed. Pergamon. (Rigid-body motion, ch. 6)"),
    "ZHOU2019": dict(src="CONSENSUS", cite="Zhou, Y. et al. (2019). On the Continuity of Rotation Representations in Neural Networks. CVPR."),
    "HOCHREITER1997": dict(src="CLASSIC", cite="Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8), 1735-1780."),
    "CHO2014": dict(src="CLASSIC", cite="Cho, K. et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation (GRU). EMNLP."),
    "BAI2018": dict(src="CLASSIC", cite="Bai, S., Kolter, J. Z., Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv:1803.01271."),
    "ALAHI2016": dict(src="CONSENSUS", cite="Alahi, A. et al. (2016). Social LSTM: Human Trajectory Prediction in Crowded Spaces. CVPR."),
    "OPREA2020": dict(src="CONSENSUS", cite="Oprea, S. et al. (2020). A Review on Deep Learning Techniques for Video Prediction. IEEE TPAMI."),
    "GUO2017": dict(src="CONSENSUS", cite="Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML."),
    "LAKSHMINARAYANAN2017": dict(src="CONSENSUS", cite="Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS."),
    "KIRKPATRICK2017": dict(src="CONSENSUS", cite="Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS 114(13), 3521-3526."),
    "DELANGE2021": dict(src="CONSENSUS", cite="De Lange, M. et al. (2021). A continual learning survey: Defying forgetting in classification tasks. IEEE TPAMI."),
    "ROLNICK2019": dict(src="CLASSIC", cite="Rolnick, D. et al. (2019). Experience Replay for Continual Learning. NeurIPS."),
    "KALMAN1960": dict(src="CLASSIC", cite="Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. J. Basic Engineering 82(1), 35-45."),
    "BARSHALOM2001": dict(src="BOOK", cite="Bar-Shalom, Y., Li, X. R., Kirubarajan, T. (2001). Estimation with Applications to Tracking and Navigation. Wiley."),
    "ZIVKOVIC2004": dict(src="CLASSIC", cite="Zivkovic, Z. (2004). Improved adaptive Gaussian mixture model for background subtraction. ICPR."),
    "ZHANG2000": dict(src="CLASSIC", cite="Zhang, Z. (2000). A flexible new technique for camera calibration. IEEE TPAMI 22(11), 1330-1334."),
    "HARTLEY2004": dict(src="BOOK", cite="Hartley, R., Zisserman, A. (2004). Multiple View Geometry in Computer Vision, 2nd ed. Cambridge University Press."),
}


def cite(*keys: str) -> str:
    """Return a one-line citation string for use in log messages and the UI."""
    return "; ".join(REFS[k]["cite"] for k in keys)
