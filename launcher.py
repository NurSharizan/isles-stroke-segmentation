"""Small desktop launcher. Scientific dependencies live in a selected Python environment."""
import argparse
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading


def command(python, root, device, variant, patch, out):
    root = Path(root).resolve()
    if not (root / 'device_check.py').is_file():
        raise ValueError('Select the repository folder containing device_check.py.')
    if not Path(python).is_file():
        raise ValueError('Select the Python executable inside your installed environment.')
    if Path(out).exists():
        raise ValueError('Choose a new output filename to preserve earlier reports.')
    return [str(python), '-u', str(root / 'device_check.py'), '--device', device,
            '--variant', variant, '--patch', str(patch), '--out', str(out)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps({'launcher': 'PASS', 'training_supported_by_launcher': False}))
        return
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    window = tk.Tk()
    window.title('ISLES — compatibility check')
    window.geometry('880x620')
    base = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).parent
    fields = {}
    frame = ttk.Frame(window, padding=16)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='ISLES hardware acceptance test', font=('', 16, 'bold')).pack(anchor='w')
    ttk.Label(frame, text='Synthetic data only • no patient files • no long training run').pack(anchor='w', pady=(4, 12))

    def browse(var, mode):
        value = filedialog.askdirectory() if mode == 'folder' else (
            filedialog.asksaveasfilename(defaultextension='.json') if mode == 'save' else filedialog.askopenfilename())
        if value:
            var.set(value)

    for key, label, default, mode in [
        ('root', 'Repository folder', str(base), 'folder'),
        ('python', 'Environment Python', '' if getattr(sys, 'frozen', False) else sys.executable, 'file'),
        ('out', 'New result file', str(Path.home() / 'isles_device_check.json'), 'save')]:
        row = ttk.Frame(frame); row.pack(fill='x', pady=3)
        ttk.Label(row, text=label, width=22).pack(side='left')
        fields[key] = tk.StringVar(value=default)
        ttk.Entry(row, textvariable=fields[key]).pack(side='left', fill='x', expand=True)
        ttk.Button(row, text='Browse', command=lambda v=fields[key], m=mode: browse(v, m)).pack(side='left')
    for key, label, values in [('device', 'Device', ['auto','mps','cuda','cpu']),
        ('variant', 'Model', ['L_DWI_ADC','M_DWI_ADC','L_DWI','SegResNet_DWI_ADC']),
        ('patch', 'Patch size', ['32','48','64','96'])]:
        row=ttk.Frame(frame); row.pack(fill='x', pady=3)
        ttk.Label(row,text=label,width=22).pack(side='left')
        fields[key]=tk.StringVar(value=values[0])
        ttk.Combobox(row,textvariable=fields[key],values=values,state='readonly').pack(side='left')
    ttk.Label(frame,text='Start with 32 on an 8 GB Mac. This does not certify the original 96³ protocol.').pack(anchor='w',pady=8)
    messages = queue.Queue()
    active = [None]
    log=tk.Text(frame,wrap='word',height=16); log.pack(fill='both',expand=True,pady=8)

    def start():
        try:
            argv = command(**{k:v.get() for k,v in fields.items()})
            process=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding='utf-8',errors='replace',cwd=fields['root'].get())
        except Exception as e:
            messagebox.showerror('Cannot start',str(e));return
        active[0]=process;button.configure(state='disabled')
        def read():
            for line in process.stdout:
                messages.put(line)
            messages.put(('done',process.wait()))
        threading.Thread(target=read,daemon=True).start()

    def poll():
        while not messages.empty():
            msg=messages.get()
            if isinstance(msg,tuple):
                log.insert('end',f'\nFinished with exit code {msg[1]}. Inspect the JSON report.\n')
                active[0]=None;button.configure(state='normal')
            else:log.insert('end',msg)
            log.see('end')
        window.after(100,poll)

    def close():
        if active[0] is not None and active[0].poll() is None:
            messagebox.showinfo('Check is running','Wait for the hardware check to finish before closing.');return
        window.destroy()
    button=ttk.Button(frame,text='Run compatibility check',command=start);button.pack(anchor='e')
    window.protocol('WM_DELETE_WINDOW',close);poll();window.mainloop()


if __name__ == '__main__':
    main()
