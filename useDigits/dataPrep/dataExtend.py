import json
import os
import copy


def parse_moca(entry):
	try:
		m = entry.get('label', {}).get('MOCA', None)
		if m is None:
			return None
		# some entries use '/' or '-' or ''
		m = str(m).strip()
		if not m or m in ['/', '-']:
			return None
		return int(float(m))
	except Exception:
		return None


def extend_dataset(src_path, out_path):
	with open(src_path, 'r', encoding='utf-8') as f:
		data = json.load(f)

	high = []  # MOCA >= 26
	low = []   # MOCA < 26
	other = [] # missing/invalid MOCA

	for entry in data:
		m = parse_moca(entry)
		if m is None:
			other.append(entry)
		elif m >= 26:
			high.append(entry)
		else:
			low.append(entry)

	high_count = len(high)
	low_count = len(low)

	print(f"before: MOCA>=26 = {high_count}, MOCA<26 = {low_count}, unknown = {len(other)}")

	# Determine minority and majority groups
	if low_count == 0 and high_count == 0:
		print('No numeric MOCA labels found; nothing to do.')
		extended = data
	else:
		if low_count < high_count:
			minority = low
			majority_count = high_count
			minority_name = 'low'
		else:
			minority = high
			majority_count = low_count
			minority_name = 'high'

		# If minority is empty, cannot duplicate
		if len(minority) == 0:
			print('Minority group empty; no duplication performed.')
			extended = data
		else:
			# We'll duplicate the whole minority group as "one group" each iteration
			extended = list(data)
			cur_minority_count = len(minority)
			# Continue adding while adding one more full duplication would NOT make minority exceed majority
			while cur_minority_count + len(minority) <= majority_count:
				# Append deep copies of minority entries
				for e in minority:
					extended.append(copy.deepcopy(e))
				cur_minority_count += len(minority)

			print(f"after: minority ({minority_name}) count = {cur_minority_count}, majority = {majority_count}")

	# write output
	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	with open(out_path, 'w', encoding='utf-8') as f:
		json.dump(extended, f, ensure_ascii=False, indent=2)

	print(f'Wrote extended dataset to {out_path}')


if __name__ == '__main__':
	script_dir = os.path.dirname(__file__)
	src = os.path.join(script_dir, '..', 'data', 'data.json')
	src = os.path.normpath(src)
	out = os.path.join(script_dir, '..', 'data', 'data_MOCA_extend.json')
	out = os.path.normpath(out)
	extend_dataset(src, out)
