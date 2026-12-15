Compared person-instances (hand label is one of the 5 postures): 215

| pair | agreement | Cohen's kappa |
|---|---|---|
| hand vs Gemini | 0.99 | 0.98 |
| pipeline vs hand (official) | 0.73 | 0.61 |
| pipeline vs Gemini | 0.74 | 0.62 |

Where hand and Gemini disagree (rows = hand, columns = Gemini):

|                 |   Gemini Standing |   Gemini Sitting |   Gemini Lying down |   Gemini Bending |   Gemini Squatting |   Gemini Unknown |
|:----------------|------------------:|-----------------:|--------------------:|-----------------:|-------------------:|-----------------:|
| hand Standing   |                92 |                0 |                   0 |                0 |                  0 |                0 |
| hand Sitting    |                 0 |                0 |                   0 |                0 |                  0 |                0 |
| hand Lying down |                 0 |                0 |                  94 |                0 |                  0 |                0 |
| hand Bending    |                 0 |                0 |                   0 |               11 |                  2 |                0 |
| hand Squatting  |                 0 |                0 |                   0 |                0 |                 16 |                0 |

Pipeline wrong where Gemini agreed with the hand label: 55 (clear pipeline errors). Frames: [56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208]
