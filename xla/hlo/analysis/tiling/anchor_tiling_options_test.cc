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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

TEST(AnchorTilingOptionsTest, EmptyOptionsUseDefaults) {
  DebugOptions debug_options;
  EXPECT_THAT(ApplyAnchorTilingOptionsFlag("", debug_options), IsOk());
  EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
              IsEmpty());
  EXPECT_THAT(ParseAnchorTilingOptions(debug_options),
              IsOkAndHolds(AnchorTilingOptions{.all = false}));
}

TEST(AnchorTilingOptionsTest, ParsesValidBoolValues) {
  struct BoolOptionCase {
    const char* value;
    bool expected;
  };
  constexpr BoolOptionCase kCases[] = {
      {"true", true}, {"false", false}, {"1", true}, {"0", false}};
  for (const auto& [value, expected] : kCases) {
    DebugOptions debug_options;
    EXPECT_THAT(ApplyAnchorTilingOptionsFlag(absl::StrCat("all=", value),
                                             debug_options),
                IsOk())
        << value;
    EXPECT_THAT(ParseAnchorTilingOptions(debug_options),
                IsOkAndHolds(AnchorTilingOptions{.all = expected}))
        << value;
  }
}

TEST(AnchorTilingOptionsTest, ApplyFlagSupportsBareKeyAndOverrides) {
  DebugOptions debug_options;
  EXPECT_THAT(ApplyAnchorTilingOptionsFlag("all", debug_options), IsOk());
  EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
              UnorderedElementsAre(Pair("all", "true")));

  // An empty flag leaves existing options intact.
  EXPECT_THAT(ApplyAnchorTilingOptionsFlag("", debug_options), IsOk());
  EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
              UnorderedElementsAre(Pair("all", "true")));

  // Duplicate keys take the last value.
  EXPECT_THAT(ApplyAnchorTilingOptionsFlag("all=true,all=false", debug_options),
              IsOk());
  EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
              UnorderedElementsAre(Pair("all", "false")));
}

TEST(AnchorTilingOptionsTest, ApplyFlagLeavesOptionsUnmodifiedOnError) {
  for (const char* flag_value :
       {"all=false,unknown=true", "all=invalid,all=false", "all=", "=true",
        "all=false,"}) {
    DebugOptions debug_options;
    ASSERT_THAT(ApplyAnchorTilingOptionsFlag("all=true", debug_options),
                IsOk());
    EXPECT_THAT(ApplyAnchorTilingOptionsFlag(flag_value, debug_options),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << flag_value;
    EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
                UnorderedElementsAre(Pair("all", "true")))
        << flag_value;
  }
}

TEST(AnchorTilingOptionsTest, UnknownKeyReturnsInvalidArgument) {
  DebugOptions debug_options;
  EXPECT_THAT(
      ApplyAnchorTilingOptionsFlag("unknown_key=true", debug_options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("unknown_key"))));
  EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
              IsEmpty());

  (*debug_options
        .mutable_xla_experimental_anchor_tiling_options())["unknown_key"] =
      "true";
  EXPECT_THAT(
      ParseAnchorTilingOptions(debug_options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("unknown_key"))));
}

TEST(AnchorTilingOptionsTest, InvalidBoolReturnsInvalidArgument) {
  for (const char* value : {"invalid", ""}) {
    DebugOptions debug_options;
    EXPECT_THAT(
        ApplyAnchorTilingOptionsFlag(absl::StrCat("all=", value),
                                     debug_options),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                       HasSubstr("Invalid boolean value"))))
        << value;
    EXPECT_THAT(debug_options.xla_experimental_anchor_tiling_options(),
                IsEmpty())
        << value;

    (*debug_options.mutable_xla_experimental_anchor_tiling_options())["all"] =
        value;
    EXPECT_THAT(
        ParseAnchorTilingOptions(debug_options),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                       HasSubstr("Invalid boolean value"))))
        << value;
  }
}

TEST(AnchorTilingOptionsTest, MultipleEntriesProcessedInSortedOrder) {
  DebugOptions debug_options;
  auto* options =
      debug_options.mutable_xla_experimental_anchor_tiling_options();
  (*options)["all"] = "true";
  (*options)["z_unknown"] = "true";
  (*options)["b_unknown"] = "true";
  EXPECT_THAT(
      ParseAnchorTilingOptions(debug_options),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("xla_experimental_anchor_tiling_options"),
                     HasSubstr("b_unknown"))));
}

}  // namespace
}  // namespace xla
