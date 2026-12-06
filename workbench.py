"""Desktop front end for explicit portable FP32 research workflows."""
from pathlib import Path
import queue
import subprocess
import sys
import threading


def find_root():
    start=Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
    return next((p for p in [start,*start.parents] if (p/'portable.py').is_file()),start)


def make_command(values):
    v=values; root=Path(v['root']).expanduser().resolve()
    python=Path(v['python']).expanduser()
    if not (root/'portable.py').is_file(): raise ValueError('Choose the source folder containing portable.py.')
    if not python.is_file(): raise ValueError('Choose the environment Python executable; pasting a hidden .venv path is supported.')
    if not v['out'].strip(): raise ValueError('Choose a separate output folder.')
    action=v['action']
    if action not in ('train','predict','evaluate','freeze'): raise ValueError('Unknown workflow.')
    args=[str(python),'-u',str(root/'portable.py'),action,'--device',v['device'],'--patch',v['patch'],'--out',str(Path(v['out']).expanduser().resolve())]
    if v.get('study_options','').strip():
        option_path=Path(v['study_options']).expanduser().resolve()
        if not option_path.is_file(): raise ValueError('Choose an existing study/recipe JSON.')
        args += ['--study-config' if action=='train' else '--recipe',str(option_path)]
    if action!='predict':
        if not (Path(v['data']).expanduser()/'split.json').is_file(): raise ValueError('Prepared dataset must contain split.json.')
        args += ['--data',str(Path(v['data']).expanduser().resolve())]
    if action!='train':
        if not Path(v['checkpoint']).expanduser().is_file(): raise ValueError('Select a model checkpoint.')
        args += ['--checkpoint',str(Path(v['checkpoint']).expanduser().resolve())]
    if action=='train':
        if int(v['steps'])<1: raise ValueError('Updates must be positive.')
        args += ['--variant',v['variant'],'--steps',v['steps']]
        if v['smoke']: args += ['--smoke']
        if v['resume']: args += ['--resume']
    if action=='predict':
        if not Path(v['input']).expanduser().is_file(): raise ValueError('Select a prepared .npz input.')
        args += ['--input',str(Path(v['input']).expanduser().resolve())]
    if action=='evaluate':
        args += ['--split',v['split']]
        if v['split']=='test':
            if not Path(v['freeze']).expanduser().is_file(): raise ValueError('Select the frozen protocol JSON for test evaluation.')
            args += ['--freeze',str(Path(v['freeze']).expanduser().resolve())]
        if v['predictions']: args += ['--save-predictions']
    return args


def main():
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    root=find_root(); window=tk.Tk();window.title('ISLES — research workbench');window.geometry('1000x850')
    panel=ttk.Frame(window,padding=12);panel.pack(fill='both',expand=True)
    ttk.Label(panel,text='ISLES research workbench',font=('',18,'bold')).pack(anchor='w')
    ttk.Label(panel,text='Portable FP32 • prepared data • start with a small smoke run on an 8 GB Mac').pack(anchor='w')
    fields={};rows={}
    def browse(var,kind):
        result=filedialog.askdirectory() if kind=='folder' else filedialog.askopenfilename()
        if result: var.set(result)
    def entry(key,label,value,kind='folder'):
        row=ttk.Frame(panel);row.pack(fill='x',pady=2);rows[key]=row
        ttk.Label(row,text=label,width=23).pack(side='left');var=tk.StringVar(value=value);fields[key]=var
        ttk.Entry(row,textvariable=var).pack(side='left',fill='x',expand=True)
        ttk.Button(row,text='Browse',command=lambda:browse(var,kind)).pack(side='left')
    python=root/'.venv'/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
    entry('root','Repository folder',str(root));entry('python','Environment Python',str(python),'file')
    for key,label,values in [('action','Workflow',['train','predict','evaluate','freeze']),
                             ('device','Device',['auto','mps','cuda','cpu']),
                             ('patch','Patch size',['32','48','64','96']),
                             ('variant','Training model',['L_DWI_ADC','M_DWI_ADC','L_DWI','SegResNet_DWI_ADC']),
                             ('split','Evaluation partition',['val','test'])]:
        row=ttk.Frame(panel);row.pack(fill='x',pady=2);rows[key]=row
        ttk.Label(row,text=label,width=23).pack(side='left');fields[key]=tk.StringVar(value=values[0])
        ttk.Combobox(row,textvariable=fields[key],values=values,state='readonly').pack(side='left')
    entry('data','Prepared dataset',''); entry('checkpoint','Checkpoint (.pt)','','file')
    entry('input','Prepared input (.npz)','','file'); entry('freeze','Frozen test protocol','','file')
    entry('study_options','Study / recipe JSON (optional)','','file')
    entry('out','Output folder',str(Path.home()/'isles_portable_run'))
    row=ttk.Frame(panel);row.pack(fill='x',pady=2);rows['steps']=row
    ttk.Label(row,text='Requested updates',width=23).pack(side='left');fields['steps']=tk.StringVar(value='10')
    ttk.Entry(row,textvariable=fields['steps'],width=12).pack(side='left')
    for key,label,default in [('smoke','Smoke: validate only the first validation case',True),
                              ('resume','Resume same settings and output folder',False),
                              ('predictions','Save evaluation prediction masks',False)]:
        fields[key]=tk.BooleanVar(value=default);row=ttk.Checkbutton(panel,text=label,variable=fields[key]);row.pack(anchor='w');rows[key]=row
    hint=tk.StringVar();ttk.Label(panel,textvariable=hint,wraplength=950).pack(anchor='w',pady=6)
    def refresh(*_):
        action=fields['action'].get()
        enabled={'data':action!='predict','checkpoint':action!='train','input':action=='predict',
                 'freeze':action=='evaluate' and fields['split'].get()=='test','steps':action=='train',
                 'variant':action=='train','split':action=='evaluate','smoke':action=='train','resume':action=='train','predictions':action=='evaluate'}
        for key,on in enabled.items():
            widgets=rows[key].winfo_children() or [rows[key]]
            for widget in widgets:
                if isinstance(widget,ttk.Combobox):widget.configure(state='readonly' if on else 'disabled')
                elif not isinstance(widget,ttk.Label):widget.configure(state='normal' if on else 'disabled')
        hint.set({'train':'Default: no augmentation, duplicates excluded. Optional study JSON sets fine-tuning, augmentation or sampling/loss options. Pause preserves progress.',
                  'predict':'Prepared two-channel NPZ. Optional recipe JSON enables TTA, ensembles and thresholds. One model runs at a time. Reference masks are not read.',
                  'evaluate':'Validation is the default. Test evaluation requires a matching frozen protocol. Output includes native and prepared metrics.',
                  'freeze':'Freeze the chosen checkpoint and inference settings after reviewing validation. This does not open test arrays.'}[action])
    fields['action'].trace_add('write',refresh);fields['split'].trace_add('write',refresh);refresh()
    status=tk.StringVar(value='Ready')
    ttk.Label(panel,textvariable=status,wraplength=950).pack(anchor='w',pady=4)
    log=tk.Text(panel,height=10,wrap='word');log.pack(fill='both',expand=True)
    messages=queue.Queue();active=[None];run_info={}
    def start():
        try:
            values={k:v.get() for k,v in fields.items()};args=make_command(values)
            process=subprocess.Popen(args,cwd=values['root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        except Exception as e:messagebox.showerror('Cannot start',str(e));return
        active[0]=process;run_info.update(values);run_button.configure(state='disabled')
        pause.configure(state='normal' if values['action']!='freeze' else 'disabled',
            text='Pause training safely' if values['action']=='train' else 'Stop inference safely')
        status.set('Starting '+values['action']+'…')
        log.insert('end','\nStarting '+values['action']+'…\n')
        def read():
            for line in process.stdout:messages.put(line)
            messages.put(('done',process.wait()))
        threading.Thread(target=read,daemon=True).start()
    def stop():
        path=Path(run_info['out']).expanduser()
        if not (path/'RUNNING.lock').exists():
            messagebox.showinfo('Starting','Wait until startup/dataset checks finish, then request a stop.');return
        (path/'STOP_REQUESTED').touch();pause.configure(state='disabled')
        status.set('Stop requested. Waiting for the current update, inference window or metric calculation.')
        log.insert('end','Stop requested. Training pauses after an update; inference stops between windows or metric phases.\n')
    buttons=ttk.Frame(panel);buttons.pack(fill='x',pady=5)
    pause=ttk.Button(buttons,text='Pause training safely',command=stop,state='disabled');pause.pack(side='left')
    run_button=ttk.Button(buttons,text='Run selected workflow',command=start);run_button.pack(side='right')
    def poll():
        while not messages.empty():
            msg=messages.get()
            if isinstance(msg,tuple):
                log.insert('end',f'\nProcess exited with code {msg[1]}. Read the final status above.\n')
                active[0]=None;run_button.configure(state='normal');pause.configure(state='disabled')
                if msg[1]!=0:status.set('Process stopped with an error; see the log. Last committed checkpoint is preserved.')
            else:
                log.insert('end',msg)
                if any(word in msg for word in ('windows (','Checkpoint saved','Validation at','computing ',
                    'Paused safely','Training complete','Prediction saved','Evaluation complete','Inference stopped')):
                    status.set(msg.strip())
            log.see('end')
        window.after(100,poll)
    def close():
        if active[0] is not None and active[0].poll() is None:
            messagebox.showinfo('Workflow active','Use Pause/Stop and wait for the process to exit before closing.');return
        window.destroy()
    window.protocol('WM_DELETE_WINDOW',close);poll();window.mainloop()


if __name__=='__main__': main()
