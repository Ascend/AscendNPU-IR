// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

document.addEventListener("DOMContentLoaded", () => {
  const input = document.querySelector("#codeowners-search");
  if (!input) return;

  const cards = [...document.querySelectorAll(".co-card")];
  const empty = document.querySelector("#codeowners-empty");

  input.addEventListener("input", () => {
    const query = input.value.trim().toLowerCase();
    let visibleCards = 0;

    cards.forEach((card) => {
      const rows = [...card.querySelectorAll(".co-rule")];
      const groupMatches = card.dataset.search.includes(query);
      let visibleRows = 0;

      rows.forEach((row) => {
        const visible = !query || groupMatches || row.dataset.search.includes(query);
        row.hidden = !visible;
        if (visible) visibleRows += 1;
      });

      card.hidden = visibleRows === 0;
      if (visibleRows) visibleCards += 1;
    });

    empty.hidden = visibleCards !== 0;
  });
});
