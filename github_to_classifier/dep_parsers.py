
import re
import json


def parse_package_json(content: str) -> set:
    try:
        data = json.loads(content)
        deps = set()
        for section in ("dependencies", "devDependencies", "peerDependencies"):
            deps.update(data.get(section, {}).keys())
        return deps
    except Exception:
        return set()


def parse_requirements_txt(content: str) -> set:

    deps = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            continue
        if line.startswith(("git+", "hg+", "svn+", "bzr+", "http://", "https://")):
            continue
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
    return set(re.findall(r"<artifactId>([^<]+)</artifactId>", content))


def parse_build_gradle(content: str) -> set:
    return set(re.findall(r"""["']([a-zA-Z0-9._\-]+:[a-zA-Z0-9._\-]+)""", content))


def parse_composer_json(content: str) -> set:
    try:
        data = json.loads(content)
        deps = set()
        for section in ("require", "require-dev"):
            deps.update(data.get(section, {}).keys())
        return deps
    except Exception:
        return set()


def parse_cargo_toml(content: str) -> set:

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

    deps: set = set()

    pep621 = re.findall(
        r'dependencies\s*=\s*\[([^\]]*)\]',
        content, re.DOTALL | re.IGNORECASE,
    )
    for block in pep621:
        for item in re.findall(r'["\']([^"\']+)["\']', block):
            name = re.split(r'[><=!;\[@\s~]', item)[0].strip().lower()
            if name:
                deps.add(name)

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