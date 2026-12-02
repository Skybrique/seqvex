# Example datasets

The SHA-256 hashes identify the CSV bytes in this directory. The datasets are distributed under their respective terms below.

## Salary Dataset - Simple linear regression

[Salary_dataset.csv](Salary_dataset.csv) is the 30-row CSV created and published by Allena Venkata Sai Abhishek on Kaggle. The pinned source is [Kaggle version 1](https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression/versions/1), released January 10, 2023. Kaggle lists this file under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The CSV contains an unnamed row index, years of experience, and salary. Seqvex preserves the released rows and values in order. The OLS `fit_salary` example selects the two named columns.

- Reproduce by downloading version 1 and extracting `Salary_dataset.csv` from the archive.
- SHA-256 `09945d4b4876ad48c834a9b7cca91b3555d8487bab0eee13bf6d178a996c60fe`

## Donald Trump approval ratings

[trump_approval.csv](trump_approval.csv) contains 1,001 rows. FiveThirtyEight published the [original Trump Approval Ratings data](https://github.com/fivethirtyeight/data/tree/master/trump-approval-ratings), which includes individual polls and an approval trendline. FiveThirtyEight distributes these data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) through its [data licensing page](https://data.fivethirtyeight.com/).

The River developers [reshaped the FiveThirtyEight data](https://github.com/online-ml/river/blob/6af83abba269dbdaf38e9c0eaf61d82c451ad698/river/datasets/trump_approval.py) into a dated table with five polling-agency columns and FiveThirtyEight's modeled approval rating as the target. Seqvex preserves the decompressed CSV bytes from [River commit `6af83abba269dbdaf38e9c0eaf61d82c451ad698`](https://github.com/online-ml/river/blob/6af83abba269dbdaf38e9c0eaf61d82c451ad698/river/datasets/trump_approval.csv.gz). The [BSD 3-Clause notice](https://github.com/online-ml/river/blob/6af83abba269dbdaf38e9c0eaf61d82c451ad698/LICENSE) for River's contribution appears below. The CSV is used by the RLS and SGD examples.

- Reproduce by downloading the [pinned gzip file](https://raw.githubusercontent.com/online-ml/river/6af83abba269dbdaf38e9c0eaf61d82c451ad698/river/datasets/trump_approval.csv.gz) and decompressing it to `trump_approval.csv`.
- SHA-256 `aef188d04b606270e9590013282e2ede3f5f92edae1106d85d3defa483189cb0`

## River BSD 3-Clause notice

```text
BSD 3-Clause License

Copyright (c) 2020, the river developers
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
