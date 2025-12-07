
# Description:
#  description

cc_import(
    name = "cusolvermp_shared",
    shared_library = "lib/libcusolverMp.so",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cusolvermp",
    hdrs = glob(["include/cusolverMp.h"]),
    visibility = ["//visibility:public"],
    includes = ["include"],
    deps = [":cusolvermp_shared"],
)