import argparse
import os


def main_args():
    arg_parser = argparse.ArgumentParser()
    #arg_parser.add_argument('--gpt', default='gpt-3.5-turbo-16k', type=str, help='GPT model')

    arg_parser.add_argument('--dataset', default='sparc', type=str, help='dataset name')
    arg_parser.add_argument('--gpt', default='deepseek-chat', type=str, help='model name')
    arg_parser.add_argument('--api_key', default=None, type=str, help='API key (overrides env var)')
    arg_parser.add_argument('--base_url', default=None, type=str, help='API base URL for non-OpenAI providers')
    arg_parser.add_argument('--seed', default=42, type=int, help='random seed')
    arg_parser.add_argument('--api_doc', action='store_true', help='write schema according to api doc')
    arg_parser.add_argument('--pf', default='eot', type=str, choices=['no', 'eoc', 'eot'], help='format of primary and foreign keys')
    arg_parser.add_argument('--content', default=3, type=int, help='number of database records')
    arg_parser.add_argument('--db', default=4, type=int, help='number of databases')
    arg_parser.add_argument('--shot_per_db', default=4, type=int, help='number of shots per database')
    arg_parser.add_argument('--coe', action='store_true', help='chain of editions')
    arg_parser.add_argument('--dca', action='store_true', help='database contents alignment')
    # [NEW] limit number of dev examples for quick iteration (0 = run all)
    arg_parser.add_argument('--max_examples', default=0, type=int, help='limit dev examples (0=all)')
    # [H2] projection-convention rules in the system prompt (targets the 38% projection_only class)
    arg_parser.add_argument('--proj_conv', action='store_true', help='add SELECT-projection convention rules to the system prompt')
    arg_parser.add_argument('--proj_conv_mode', default='full', choices=['full', 'conservative'],
                            help='[H2b] full = all 4 rules incl aggressive SELECT*; conservative = named-cols only')
    # [NEW] verifier: V1 schema / V2 value / V3 FK checks + targeted rewrite on the CoE-SQL output
    arg_parser.add_argument('--verify', action='store_true', help='enable AST verifier + targeted rewrite')
    arg_parser.add_argument('--verifiers', default='schema,value,join', type=str,
                            help='which verifiers to enable (subset of schema,value,join)')
    arg_parser.add_argument('--max_rewrites', default=2, type=int, help='max targeted rewrites per turn')
    arg_parser.add_argument('--verify_value_cap', default=200, type=int,
                            help='max distinct values for a column domain to count as complete (V2)')
    args = arg_parser.parse_args()
    args.static = args.db * args.shot_per_db
    args.log_path = args.gpt
    args.log_path += '__seed_' + str(args.seed)
    if args.api_doc:
        args.log_path += '__api_doc'
    args.log_path += '__' + args.pf + '_pf'
    args.log_path += '__content_' + str(args.content)
    args.log_path += '__db_' + str(args.db)
    args.log_path += '__shot_per_db_' + str(args.shot_per_db)
    if args.coe:
        args.log_path += '__coe'
    if args.dca:
        args.log_path += '__dca'
    if args.verify:  # [NEW] keep verifier runs in a separate dir from the baseline
        args.log_path += '__verify_' + args.verifiers.replace(',', '-')
    if args.proj_conv:  # [H2] separate dir for the convention-prompt A/B
        args.log_path += '__projconv'
        if args.proj_conv_mode == 'conservative':  # [H2b] don't overwrite the full-rule run
            args.log_path += '_cons'
    args.log_path = os.path.join('log', args.dataset, args.log_path)
    return args


def edit_args():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--dataset', default='sparc', type=str, help='dataset name')
    arg_parser.add_argument('--max_len', default=4, type=int, help='maximum length of chain-of-editions')
    args = arg_parser.parse_args()
    return args
