"""API keys, roles and file access levels."""

import hmac
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Role:
    name: str
    levels: frozenset[str]
    can_sync: bool = False


class AccessPolicy:
    """The rules in config/access.yaml."""

    def __init__(self, default_level: str, roles: dict[str, Role], rules: list[tuple[str, str]]):
        self.default_level = default_level
        self.roles = roles
        self.rules = rules

    @classmethod
    def load(cls, path: Path) -> "AccessPolicy":
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        roles = {
            name: Role(name, frozenset(role["levels"]), role.get("can_sync") is True)
            for name, role in config["roles"].items()
        }
        rules = [(rule["pattern"].casefold(), rule["level"]) for rule in config.get("restricted_paths") or []]
        return cls(config["default_level"], roles, rules)

    def level_for(self, file_path: str) -> str:
        """The access level of a file. Only its path counts, never its content."""
        for pattern, level in self.rules:
            if fnmatchcase(file_path.casefold(), pattern):
                return level
        return self.default_level


class ApiKeys:
    """Maps API keys to roles. The role never comes from the request itself."""

    def __init__(self, setting: str, policy: AccessPolicy):
        self._keys: list[tuple[bytes, Role]] = []
        for entry in filter(None, (part.strip() for part in setting.split(","))):
            key, separator, role = entry.rpartition(":")
            if not separator or len(key) < 16 or role not in policy.roles:
                # The message must not contain the key.
                raise ValueError("Each API_KEYS entry must be key:role, with a key of 16+ characters "
                                 "and a role from the access config")
            self._keys.append((key.encode(), policy.roles[role]))

    def role_for(self, key: str) -> Role | None:
        found = None
        for known, role in self._keys:  # check all, in constant time, to leak nothing by timing
            if hmac.compare_digest(known, key.encode()):
                found = role
        return found
