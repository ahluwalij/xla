/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/hlo/analysis/tiling/anchor_tiling_options.h"

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/map.h"
#include "xla/tsl/util/sorted_range.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

absl::StatusOr<bool> ParseBoolOption(absl::string_view key,
                                     absl::string_view value) {
  bool parsed = false;
  if (absl::SimpleAtob(value, &parsed)) {
    return parsed;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Invalid boolean value '", value,
      "' for xla_experimental_anchor_tiling_options key '", key, "'."));
}

absl::Status ApplyOptionEntry(absl::string_view key, absl::string_view value,
                              AnchorTilingOptions& parsed) {
  if (key == "all") {
    ABSL_ASSIGN_OR_RETURN(parsed.all, ParseBoolOption(key, value));
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Unknown xla_experimental_anchor_tiling_options key: '", key, "'."));
}

}  // namespace

absl::Status ApplyAnchorTilingOptionsFlag(absl::string_view flag_value,
                                          DebugOptions& debug_options) {
  if (flag_value.empty()) {
    return absl::OkStatus();
  }
  struct Entry {
    absl::string_view key;
    absl::string_view value;
  };
  AnchorTilingOptions parsed;
  std::vector<Entry> entries;
  for (absl::string_view part : absl::StrSplit(flag_value, ',')) {
    absl::string_view key = part;
    absl::string_view value = "true";
    if (std::size_t eq_pos = part.find('=');
        eq_pos != absl::string_view::npos) {
      key = part.substr(0, eq_pos);
      value = part.substr(eq_pos + 1);
    }
    ABSL_RETURN_IF_ERROR(ApplyOptionEntry(key, value, parsed));
    entries.push_back({key, value});
  }
  auto* options_map =
      debug_options.mutable_xla_experimental_anchor_tiling_options();
  for (const auto& [key, value] : entries) {
    (*options_map)[key] = std::string(value);
  }
  return absl::OkStatus();
}

absl::StatusOr<AnchorTilingOptions> ParseAnchorTilingOptions(
    const DebugOptions& debug_options) {
  AnchorTilingOptions parsed;
  for (const auto& [key, value] : tsl::KeySortedRange(
           debug_options.xla_experimental_anchor_tiling_options())) {
    ABSL_RETURN_IF_ERROR(ApplyOptionEntry(key, value, parsed));
  }
  return parsed;
}

}  // namespace xla
