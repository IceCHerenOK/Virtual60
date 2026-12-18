from engine17 import *
import argparse
p=argparse.ArgumentParser()
p.add_argument('action',choices=['save','resolve','ask','forget','list','session'])
p.add_argument('question',nargs='?')
p.add_argument('answer',nargs='?')
args=p.parse_args()
if args.action not in ('list','session') and not args.question:p.error('question required')
if args.action in ('save','resolve') and not args.answer:p.error('answer required')
mem=Memory(root17/'local-multi.sqlite',Retriever(spin=False) if args.action not in ('list','forget') else None)
def ask(q):
    r=mem.lookup(q)
    if not r:print('Нет однозначной подтверждённой записи.');return
    print('Точное совпадение' if norm(q)==norm(r[0]) else 'Возможное совпадение, проверьте вопрос',r[0],r[1],f'({r[2]})')
if args.action=='ask':ask(args.question)
elif args.action=='list':
    for q,a,s,_,c in mem.records():print(q,a,s,('КОНФЛИКТ '+c) if c else '')
elif args.action=='forget':mem.forget(args.question)
elif args.action=='session':
    print('put Вопрос|Ответ, recent, confirm Вопрос, ask Вопрос, quit')
    while True:
        try:op,_,text=input('> ').partition(' ')
        except EOFError:break
        if op=='quit':break
        try:
            if op=='put':print(mem.remember(*text.split('|',1),'session'))
            elif op=='recent':print(list(mem.recent.values()))
            elif op=='confirm':print(mem.confirm(text))
            elif op=='ask':ask(text)
        except (KeyError,ValueError,TypeError) as err:print('Ошибка ввода',err)
else:print(mem.remember(args.question,args.answer,'user',True,args.action=='resolve'))
mem.close()

