import os
import json
import argparse
import pandas as pd


def clean(val):
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() == "nan":
        return ""
    return s


def generate_labels(excel_path: str, videos_dir: str):
    eyes_df = pd.read_excel(excel_path, sheet_name='眼动', dtype=str)
    main_df = pd.read_excel(excel_path, sheet_name='总表', dtype=str)

    # Normalize columns to remove accidental surrounding spaces
    eyes_df.columns = [c.strip() for c in eyes_df.columns]
    main_df.columns = [c.strip() for c in main_df.columns]

    # Ensure lookup columns exist
    if '就诊号' not in eyes_df.columns or '总表编号' not in eyes_df.columns:
        raise ValueError('Missing required columns in sheet 眼动: 就诊号 or 总表编号')
    if '编号' not in main_df.columns:
        raise ValueError('Missing required column 在 总表: 编号')

    folders = [d for d in os.listdir(videos_dir) if os.path.isdir(os.path.join(videos_dir, d))]

    summary = {"processed": 0, "missing_eyes": [], "missing_main": []}

    for folder in folders:
        folder_path = os.path.join(videos_dir, folder)
        # find in 眼动 by 就诊号
        matched = eyes_df[eyes_df['就诊号'].astype(str).str.strip() == folder]
        if matched.empty:
            summary['missing_eyes'].append(folder)
            continue

        table_id = clean(matched.iloc[0].get('总表编号', ''))
        if not table_id:
            summary['missing_main'].append(folder)
            continue

        main_matched = main_df[main_df['编号'].astype(str).str.strip() == table_id]
        if main_matched.empty:
            summary['missing_main'].append(folder)
            continue

        mmse = clean(main_matched.iloc[0].get('MMSE分值', ''))
        moca = clean(main_matched.iloc[0].get('MOCA', ''))

        data = {"MMSE": mmse, "MOCA": moca}

        out_path = os.path.join(folder_path, 'label.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        summary['processed'] += 1

    return summary


def main():
    parser = argparse.ArgumentParser(description='Generate label.json files from Excel')
    parser.add_argument('--excel', '-e', default=r"D:\_work\Microsoft\_work\GraduationProject\material\eyemovment-PG-Pure.xlsx")
    parser.add_argument('--videos', '-v', default=r"D:\_work\Programming\Datasets\eyemovement\PG-Videos")
    args = parser.parse_args()

    summary = generate_labels(args.excel, args.videos)
    print(f"Processed: {summary['processed']}")
    if summary['missing_eyes']:
        print(f"Missing in 眼动 (就诊号 not found): {len(summary['missing_eyes'])}")
    if summary['missing_main']:
        print(f"Missing main matches or 总表编号 empty: {len(summary['missing_main'])}")


if __name__ == '__main__':
    main()
