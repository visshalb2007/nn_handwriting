/* Pre-recorded stroke paths for Play demo, tuned per recognition mode.
 * Each path is authored in the same 320x320 logical stroke space as the pad
 * and smoothed with Catmull-Rom interpolation at startup. These are demo
 * strokes, not dataset samples. Digit paths are the v1.1.0 set; alphabet paths
 * were checked against the trained models (see tests).
 */

import { smoothPolyline } from "./demo.js";

const RAW = {
  digits: [
    {
      label: "0",
      strokes: [[
        [170, 58], [130, 66], [96, 100], [76, 154], [80, 210], [110, 248], [160, 262], [210, 246],
        [242, 204], [248, 148], [228, 98], [192, 64], [160, 56], [132, 62],
      ]],
    },
    {
      label: "3",
      strokes: [
        [[94, 92], [118, 70], [158, 60], [198, 66], [224, 88], [222, 116], [198, 138], [160, 148], [136, 150]],
        [[136, 150], [172, 152], [204, 166], [226, 190], [228, 220], [208, 244], [174, 256], [134, 254], [98, 240], [82, 222]],
      ],
    },
    {
      label: "7",
      strokes: [
        [[90, 88], [125, 80], [166, 76], [222, 80], [242, 88]],
        [[242, 96], [230, 126], [216, 168], [195, 186], [150, 236], [128, 262]],
      ],
    },
    {
      label: "4",
      strokes: [
        [[180, 72], [152, 120], [126, 160], [94, 180], [130, 186], [182, 182], [258, 174]],
        [[210, 72], [210, 130], [205, 188], [202, 258]],
      ],
    },
  ],
  upper: [
    {
      label: "A",
      strokes: [
        [[162, 60], [135, 120], [105, 190], [72, 262]],
        [[162, 60], [190, 120], [220, 190], [250, 262]],
        [[104, 192], [170, 190], [222, 190]],
      ],
    },
    {
      label: "E",
      strokes: [
        [[110, 66], [108, 260]],
        [[105, 68], [230, 64]],
        [[108, 160], [212, 158]],
        [[108, 258], [232, 254]],
      ],
    },
    {
      label: "T",
      strokes: [
        [[74, 76], [160, 72], [248, 76]],
        [[160, 74], [158, 260]],
      ],
    },
    {
      label: "X",
      strokes: [
        [[94, 68], [160, 164], [230, 258]],
        [[228, 68], [160, 164], [90, 260]],
      ],
    },
  ],
  lower: [
    {
      label: "a",
      strokes: [
        [[192, 152], [170, 128], [134, 122], [100, 140], [86, 172], [98, 208], [132, 224], [170, 214], [194, 190]],
        [[196, 130], [194, 180], [198, 222], [212, 242]],
      ],
    },
    {
      label: "c",
      strokes: [[[202, 146], [176, 126], [140, 124], [106, 148], [92, 182], [104, 218], [140, 240], [178, 234], [204, 212]]],
    },
    {
      label: "e",
      strokes: [[
        [104, 180], [172, 178], [200, 160], [190, 134], [162, 122], [128, 130], [102, 158], [94, 190],
        [108, 222], [142, 240], [180, 234], [204, 216],
      ]],
    },
    {
      label: "t",
      strokes: [
        [[160, 76], [158, 150], [160, 216], [178, 242], [206, 226]],
        [[118, 126], [204, 122]],
      ],
    },
  ],
  mixed: [
    {
      label: "A",
      strokes: [
        [[162, 60], [135, 120], [105, 190], [72, 262]],
        [[162, 60], [190, 120], [220, 190], [250, 262]],
        [[104, 192], [170, 190], [222, 190]],
      ],
    },
    {
      label: "E",
      strokes: [
        [[110, 66], [108, 260]],
        [[105, 68], [230, 64]],
        [[108, 160], [212, 158]],
        [[108, 258], [232, 254]],
      ],
    },
    {
      label: "a",
      strokes: [
        [[192, 152], [170, 128], [134, 122], [100, 140], [86, 172], [98, 208], [132, 224], [170, 214], [194, 190]],
        [[196, 130], [194, 180], [198, 222], [212, 242]],
      ],
    },
    {
      label: "n",
      strokes: [
        [[106, 132], [106, 242]],
        [[106, 162], [134, 132], [168, 132], [190, 158], [192, 242]],
      ],
    },
  ],
};

function buildMode(rawTracks) {
  return rawTracks.map((track) => ({
    label: track.label,
    strokes: track.strokes.map((stroke) => smoothPolyline(stroke, 9)),
  }));
}

export const DEMO_TRACKS = {
  digits: buildMode(RAW.digits),
  upper: buildMode(RAW.upper),
  lower: buildMode(RAW.lower),
  mixed: buildMode(RAW.mixed),
};

/** Target extent used when evaluating demo strokes (mirrors pack meta). */
export function demoLabel(tracks, index) {
  return tracks[index % tracks.length].label;
}
