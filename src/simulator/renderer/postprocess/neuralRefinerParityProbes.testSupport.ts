/**
 * Test-only PyTorch FP32 reference parity probes for EchoRealNet-GL v11 (v11b_16ch_4frame_vividsep_a100).
 * Deliberately kept out of production imports so zero test fixtures enter the app or worker bundles.
 */
export interface RefinerParityProbeV11 {
  readonly lines: number;
  readonly samples: number;
  readonly styleId: number;
  readonly harmonics: boolean;
  readonly beam: readonly [number, number, number, number];
  readonly valid: 0 | 1 | 2 | 3;
  readonly mean: number;
  readonly std: number;
  readonly pts: ReadonlyArray<{ readonly l: number; readonly s: number; readonly val: number }>;
}

export const REFINER_V11_PROBE_VARIANT = 'v11b_16ch_4frame_vividsep_a100';

export const REFINER_V11_PARITY_PROBES: Readonly<Record<string, RefinerParityProbeV11>> = {
  "vivid_thi_v0": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 0,
    "mean": 0.49691,
    "std": 0.1754295,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.489375
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7509757
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.446503
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7700823
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4612635
      }
    ]
  },
  "vivid_thi_v1": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 1,
    "mean": 0.4958557,
    "std": 0.1743,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4921161
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7500958
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.44231
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7713463
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4618095
      }
    ]
  },
  "vivid_thi_v2": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 2,
    "mean": 0.494521,
    "std": 0.1728236,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4946228
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7502388
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4419761
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7702048
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4628383
      }
    ]
  },
  "vivid_thi_v3": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 3,
    "mean": 0.4959835,
    "std": 0.1765449,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4900317
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7484041
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4446657
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7702597
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4606444
      }
    ]
  },
  "vivid_fund_v0": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 0,
    "mean": 0.5037024,
    "std": 0.1612378,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4981824
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.748746
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4540001
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7627689
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4651397
      }
    ]
  },
  "vivid_fund_v1": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 1,
    "mean": 0.5022619,
    "std": 0.1633159,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4988134
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7479724
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4533232
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7714862
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4639189
      }
    ]
  },
  "vivid_fund_v2": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 2,
    "mean": 0.5014858,
    "std": 0.1654214,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4990531
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.74741
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4551396
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7810549
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4642621
      }
    ]
  },
  "vivid_fund_v3": {
    "lines": 25,
    "samples": 33,
    "styleId": 0,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 3,
    "mean": 0.5040373,
    "std": 0.1620621,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4991023
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7493575
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4492196
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7729295
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4657339
      }
    ]
  },
  "epiq_thi_v0": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 0,
    "mean": 0.4942069,
    "std": 0.1506445,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4837762
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.6711847
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4465913
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7545273
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4767449
      }
    ]
  },
  "epiq_thi_v1": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 1,
    "mean": 0.4940604,
    "std": 0.1516272,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4831963
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.6710026
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4442526
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7608829
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4776736
      }
    ]
  },
  "epiq_thi_v2": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 2,
    "mean": 0.4926739,
    "std": 0.1521807,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4819153
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.6703719
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4435077
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7639194
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4781102
      }
    ]
  },
  "epiq_thi_v3": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 3,
    "mean": 0.4922841,
    "std": 0.1521311,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4794331
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.6679487
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.436722
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7559418
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4760262
      }
    ]
  },
  "epiq_fund_v0": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 0,
    "mean": 0.5041258,
    "std": 0.1515021,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.5160297
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7092619
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4679642
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7586274
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4669447
      }
    ]
  },
  "epiq_fund_v1": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 1,
    "mean": 0.5026485,
    "std": 0.1521106,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.5188234
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7092962
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4634392
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7592969
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4665682
      }
    ]
  },
  "epiq_fund_v2": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 2,
    "mean": 0.5014603,
    "std": 0.1534379,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.5209765
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.708615
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4641935
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7658171
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4659429
      }
    ]
  },
  "epiq_fund_v3": {
    "lines": 25,
    "samples": 33,
    "styleId": 1,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 3,
    "mean": 0.5046962,
    "std": 0.1514596,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.516472
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7081769
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4598165
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7677056
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.468612
      }
    ]
  },
  "pocus_thi_v0": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 0,
    "mean": 0.522028,
    "std": 0.1916179,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4974667
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.8381798
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4976162
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7778427
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4682759
      }
    ]
  },
  "pocus_thi_v1": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 1,
    "mean": 0.5217643,
    "std": 0.1914771,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4984941
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.8376785
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4965819
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7839749
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4680357
      }
    ]
  },
  "pocus_thi_v2": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 2,
    "mean": 0.5213598,
    "std": 0.1918577,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.5003241
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.8371019
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4993778
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7933512
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4687389
      }
    ]
  },
  "pocus_thi_v3": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": true,
    "beam": [
      1,
      0,
      0,
      0
    ],
    "valid": 3,
    "mean": 0.520713,
    "std": 0.1923288,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4987806
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.8399472
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.490806
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.7791589
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4688115
      }
    ]
  },
  "pocus_fund_v0": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 0,
    "mean": 0.5223639,
    "std": 0.18241,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4998752
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7753385
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.5035285
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.8458605
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.470119
      }
    ]
  },
  "pocus_fund_v1": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 1,
    "mean": 0.5215748,
    "std": 0.1843798,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.5010686
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7754492
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4994975
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.8557279
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4715534
      }
    ]
  },
  "pocus_fund_v2": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 2,
    "mean": 0.5221831,
    "std": 0.1872261,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.5023785
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.7753674
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.5070497
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.8670603
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.473052
      }
    ]
  },
  "pocus_fund_v3": {
    "lines": 25,
    "samples": 33,
    "styleId": 2,
    "harmonics": false,
    "beam": [
      -1,
      -0.5,
      0.25,
      -0.2
    ],
    "valid": 3,
    "mean": 0.5207437,
    "std": 0.1821306,
    "pts": [
      {
        "l": 0,
        "s": 0,
        "val": 0.4995235
      },
      {
        "l": 2,
        "s": 5,
        "val": 0.775235
      },
      {
        "l": 12,
        "s": 16,
        "val": 0.4994388
      },
      {
        "l": 18,
        "s": 27,
        "val": 0.8413413
      },
      {
        "l": 24,
        "s": 32,
        "val": 0.4702485
      }
    ]
  }
};
