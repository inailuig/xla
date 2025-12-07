"""Provides the repository macro to import cusolvermp."""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

def repo():
    """Imports cusolvermp."""
    tf_http_archive(
        name = "cusolvermp",
        sha256 = "4c1a2688ec0072dec6d9d2303b489a48ad34a419e42ba05f51af68a43221fed6",
        strip_prefix = "libcusolvermp-linux-sbsa-0.7.2.888_cuda12-archive",
        urls = tf_mirror_urls("https://developer.download.nvidia.com/compute/cusolvermp/redist/libcusolvermp/linux-sbsa/libcusolvermp-linux-sbsa-0.7.2.888_cuda12-archive.tar.xz"),
        build_file = "//third_party/cusolvermp:cusolvermp.BUILD",
    )


