"""Whether every file the app's voice lists name can be downloaded, or waits in work/ to be uploaded.

    python builders/check_release.py ../espeak-ng [--upload-list]

Model, config and the companions its config names ({path, size_bytes, md5_digest}), and each voice's sample.
Online: a release asset of that size, and of the same bytes where work/ has the file. Reads GitHub
through `gh api`; uploads nothing. --upload-list: the waiting files, one a line. Exit 1 on a problem.
"""
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DOWNLOADS = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/"
REPO = "repos/animeshahilya/sherpa-onnx-respin-syspin/releases"
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work")
ASSETS = "android/assets/piper/"


def github(path):
	out = subprocess.run(["gh", "api", "--paginate", "--jq", ".[] | [.id, .tag_name // .name, .size // 0, .digest // \"\"] | @tsv", path],
		capture_output=True, text=True, encoding="utf-8", check=True).stdout
	return [line.split("\t") for line in out.splitlines()]


def digest(path, kind):
	with open(path, "rb") as f:
		return hashlib.file_digest(f, kind).hexdigest()


def read_config(path, md5):
	"""A config's bytes, from work/ or else from its release; None when neither is the one in the lists."""
	def local():
		with open(os.path.join(WORK, path), "rb") as f:
			return f.read()

	def released():
		with urllib.request.urlopen(DOWNLOADS + path, timeout=30) as f:
			return f.read()

	for read in (local, released):
		with contextlib.suppress(OSError):
			data = read()
			if hashlib.md5(data).hexdigest() == md5:
				return data
	return None


def companions(value):
	"""Every {path, size_bytes, md5_digest} in a config."""
	if isinstance(value, dict):
		if "path" in value and "md5_digest" in value:
			yield value["path"], value["size_bytes"], value["md5_digest"].lower()
		for v in value.values():
			yield from companions(v)


def main():
	espeak = sys.argv[1]
	voices = {}
	for name in ("extra_voices.json", "pocket_voices.json"):
		with open(os.path.join(espeak, ASSETS, name), encoding="utf-8") as f:
			voices.update(json.load(f))
	wanted, problems, configs = {}, [], []  # path -> (size, md5)
	for key, voice in voices.items():
		for path, f in voice["files"].items():
			new = (f["size_bytes"], f["md5_digest"].lower())
			if wanted.setdefault(path, new) != new:
				problems.append(f"{path}: two sizes or checksums in the lists")
			if path.endswith(".json"):
				configs.append((path, new[1]))
		wanted[f"samples-v1/{key}.mp3"] = (0, None)
	with ThreadPoolExecutor(8) as pool:
		for (path, _md5), data in zip(configs, pool.map(lambda c: read_config(*c), configs)):
			if data is None:
				problems.append(f"{path}: neither the online file nor the one in work/ is the one in the lists")
				continue
			for where, size, md5 in companions(json.loads(data)):
				wanted[where] = (size, md5)
	online = {}
	for number, tag, _size, _digest in github(REPO + "?per_page=100"):
		if any(p.startswith(tag + "/") for p in wanted):
			for _id, name, size, sha in github(f"{REPO}/{number}/assets?per_page=100"):
				online[f"{tag}/{name}"] = (int(size), sha.removeprefix("sha256:"))
	waiting = []
	for path, (size, md5) in sorted(wanted.items()):
		local = os.path.join(WORK, path)
		here = os.path.isfile(local)
		if here and md5 and (os.path.getsize(local) != size or digest(local, "md5") != md5):
			here = False  # an older or newer copy: never to be uploaded for this
		if path not in online:
			(waiting if here else problems).append(path if here else f"{path}: neither online nor, as the lists have it, in work/")
			continue
		found, sha = online[path]
		if md5 and found != size:
			problems.append(f"{path}: {found} bytes online, {size} in the lists")
		elif here and md5 and sha and digest(local, "sha256") != sha:
			problems.append(f"{path}: other bytes online")
	for tag in sorted({p.split("/")[0] for p in waiting}):
		notice = f"{tag}/NOTICE.txt"  # licences go up with the voices
		if notice not in online and os.path.isfile(os.path.join(WORK, notice)):
			waiting.append(notice)
	if "--upload-list" in sys.argv:
		print("\n".join(waiting))
	else:
		total = sum(os.path.getsize(os.path.join(WORK, p)) for p in waiting)
		print(f"{len(voices)} voices, {len(wanted)} files: {len(waiting)} wait for upload ({total / 1e6:.0f} MB)")
		tags = {}
		for p in waiting:
			tags.setdefault(p.split("/")[0], []).append(p)
		for tag, paths in tags.items():
			print(f"  {tag}: {len(paths)}")
	print("\n".join("PROBLEM " + p for p in problems), file=sys.stderr)
	return bool(problems)


if __name__ == "__main__":
	sys.exit(main())
