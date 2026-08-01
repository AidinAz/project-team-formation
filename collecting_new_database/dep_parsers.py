

import re
import json


def parse_package_json(content: str) -> set:
    """Extract npm package names from package.json."""
    try:
        data = json.loads(content)
        deps = set()
        for section in ("dependencies", "devDependencies", "peerDependencies"):
            deps.update(data.get(section, {}).keys())
        return deps
    except Exception:
        return set()


def parse_requirements_txt(content: str) -> set:
    """
    Extract Python package names from requirements.txt.

    Filters out:
      - pip option flags (-r, -c, -e, -i, --index-url, etc.)
      - VCS / URL requirements  (git+https://..., http://, https://)
      - Comment-only lines and blank lines
    """
    deps = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Skip pip flags (-r other.txt, -c constraints.txt, --index-url, etc.)
        if line.startswith("-"):
            continue
        # Skip VCS and direct URL requirements
        if line.startswith(("git+", "hg+", "svn+", "bzr+", "http://", "https://")):
            continue
        # Strip version specifiers, extras, and inline comments:
        # requests[security]>=2.0,<3.0 ; python_version>="3.8" # comment
        name = re.split(r"[><=!;\[# ]", line)[0].strip().lower()
        if name:
            deps.add(name)
    return deps


def parse_gemfile(content: str) -> set:
    """Extract Ruby gem names from a Gemfile."""
    deps = set()
    for line in content.splitlines():
        m = re.match(r"""^\s*gem\s+['"]([^'"]+)['"]""", line)
        if m:
            deps.add(m.group(1).lower())
    return deps


def parse_pom_xml(content: str) -> set:
    """Extract Maven artifactIds from pom.xml."""
    return set(re.findall(r"<artifactId>([^<]+)</artifactId>", content))


def parse_build_gradle(content: str) -> set:
    """Extract Gradle dependency coordinates."""
    return set(re.findall(r"""["']([a-zA-Z0-9._\-]+:[a-zA-Z0-9._\-]+)""", content))


def parse_composer_json(content: str) -> set:
    """Extract PHP composer package names."""
    try:
        data = json.loads(content)
        deps = set()
        for section in ("require", "require-dev"):
            deps.update(data.get(section, {}).keys())
        return deps
    except Exception:
        return set()


def parse_cargo_toml(content: str) -> set:
    """
    Extract Rust crate names from Cargo.toml.

    Only lines inside [dependencies], [dev-dependencies], or
    [build-dependencies] sections are considered.  The previous regex
    matched every key=value line in the file — including [package] fields
    like name, version, edition, authors — producing large numbers of
    spurious dependencies.

    Handles both inline-table syntax  (serde = { version = "1" })
    and simple string syntax          (tokio = "1").
    """
    deps: set = set()
    dep_sections = {"[dependencies]", "[dev-dependencies]", "[build-dependencies]"}
    in_dep_section = False

    for line in content.splitlines():
        stripped = line.strip()

        # Section header — update tracking state
        if stripped.startswith("["):
            # Normalise: strip any trailing whitespace/comments after the bracket
            header = stripped.split("#")[0].strip()
            in_dep_section = header in dep_sections
            continue

        if not in_dep_section or not stripped or stripped.startswith("#"):
            continue

        # Match:  crate_name = ...   or   crate_name.feature = ...
        m = re.match(r'^([a-zA-Z0-9_\-]+)\s*[=.]', stripped)
        if m:
            deps.add(m.group(1).lower())

    return deps



def parse_pyproject_toml(content: str) -> set:
    """
    Extract Python package names from pyproject.toml.

    Handles three common layouts:
      1. PEP 621 / Hatch / PDM:
             [project]
             dependencies = ["fastapi>=0.100", "pydantic~=2.0"]
      2. Poetry:
             [tool.poetry.dependencies]
             torch = "^2.0"
             langchain = { version = "^0.1", extras = ["openai"] }
      3. Poetry dev / optional groups:
             [tool.poetry.group.dev.dependencies]

    Version specifiers, extras, inline tables, and environment markers
    are all stripped — only the bare package name is returned.
    """
    deps: set = set()

    # ── PEP 621 / Hatch / PDM style ───────────────────────────────────
    # Matches arrays like:  dependencies = ["pkg>=1.0", "other[extra]"]
    pep621 = re.findall(
        r'dependencies\s*=\s*\[([^\]]*)\]',
        content, re.DOTALL | re.IGNORECASE,
    )
    for block in pep621:
        for item in re.findall(r'["\']([^"\']+)["\']', block):
            name = re.split(r'[><=!;\[@\s~]', item)[0].strip().lower()
            if name:
                deps.add(name)

    # ── Poetry style ──────────────────────────────────────────────────
    # Section headers that contain dependencies
    dep_section_patterns = [
        r'\[tool\.poetry\.dependencies\]',
        r'\[tool\.poetry\.dev-dependencies\]',
        r'\[tool\.poetry\.group\.[^\]]+\.dependencies\]',
        r'\[tool\.poetry\.extras\]',
    ]
    dep_section_re = re.compile(
        '|'.join(dep_section_patterns), re.IGNORECASE
    )
    new_section_re = re.compile(r'^\[')

    in_dep_section = False
    for line in content.splitlines():
        stripped = line.strip()
        if dep_section_re.match(stripped):
            in_dep_section = True
            continue
        if new_section_re.match(stripped) and stripped != '[':
            in_dep_section = False
            continue
        if not in_dep_section or not stripped or stripped.startswith('#'):
            continue
        # key = value  where key is the package name
        m = re.match(r'^([a-zA-Z0-9_\-]+)\s*=', stripped)
        if m:
            name = m.group(1).lower()
            # skip non-package keys like python, optional, source
            if name not in ('python', 'optional', 'source', 'version'):
                deps.add(name)

    return deps


def parse_setup_cfg(content: str) -> set:
    """
    Extract Python package names from setup.cfg.

    Handles:
      [options]
      install_requires =
          fastapi>=0.100
          pydantic

      [options.extras_require]
      dev =
          pytest
          black
    """
    deps: set = set()
    in_requires = False

    for line in content.splitlines():
        stripped = line.strip()
        if re.match(r'(install_requires|requires)\s*=', stripped, re.IGNORECASE):
            in_requires = True
            # handle single-line:  install_requires = pkg1 pkg2
            rest = stripped.split('=', 1)[1].strip()
            if rest:
                for item in re.split(r'[,\s]+', rest):
                    name = re.split(r'[><=!;\[@]', item)[0].strip().lower()
                    if name:
                        deps.add(name)
            continue
        if re.match(r'\[options', stripped, re.IGNORECASE):
            in_requires = True
            continue
        if stripped.startswith('[') and not re.match(r'\[options', stripped, re.IGNORECASE):
            in_requires = False
            continue
        if in_requires and stripped and not stripped.startswith('#'):
            name = re.split(r'[><=!;\[@\s]', stripped)[0].strip().lower()
            if name and name not in ('install_requires', 'requires'):
                deps.add(name)

    return deps


def parse_go_mod(content: str) -> set:
    """
    Extract Go module names from go.mod.

    Handles both single-line and block require statements:
      require github.com/gin-gonic/gin v1.9.0
      require (
          github.com/gorilla/mux v1.8.0
          github.com/stretchr/testify v1.8.1
      )

    Returns the last path component of the module path as the dep name
    (e.g. github.com/gin-gonic/gin → gin) so it can be matched against
    the dep vocabulary.
    """
    deps: set = set()
    in_require = False

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith('require ('):
            in_require = True
            continue
        if in_require and stripped == ')':
            in_require = False
            continue
        if stripped.startswith('require ') and '(' not in stripped:
            parts = stripped.split()
            if len(parts) >= 2:
                name = parts[1].rstrip('/').split('/')[-1].lower()
                if name:
                    deps.add(name)
            continue
        if in_require and stripped and not stripped.startswith('//'):
            parts = stripped.split()
            if parts:
                name = parts[0].rstrip('/').split('/')[-1].lower()
                # strip version suffix like -go, -v2
                name = re.sub(r'/v\d+$', '', name)
                if name:
                    deps.add(name)

    return deps


# Registry: dependency filename → parser function
DEP_FILE_PARSERS: dict[str, callable] = {
    "package.json":     parse_package_json,
    "requirements.txt": parse_requirements_txt,
    "pyproject.toml":   parse_pyproject_toml,
    "setup.cfg":        parse_setup_cfg,
    "Gemfile":          parse_gemfile,
    "pom.xml":          parse_pom_xml,
    "build.gradle":     parse_build_gradle,
    "composer.json":    parse_composer_json,
    "Cargo.toml":       parse_cargo_toml,
    "go.mod":           parse_go_mod,
}