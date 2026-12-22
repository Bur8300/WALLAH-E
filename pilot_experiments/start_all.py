import subprocess, time
subprocess.run("pkill -f pilot_openvla.py; sleep 3", shell=True)
for w, tasks in enumerate(["0,1", "2,3", "4,5", "6,7", "8,9"]):
    subprocess.Popen(f"cd /content && MPLBACKEND=Agg nohup /content/venv/bin/python /content/pilot_openvla.py --tasks {tasks} --trials 5 --seed {7+w} --out /content/out/w{w} > /content/w{w}.log 2>&1 &", shell=True)
    time.sleep(20)
print("5 workers started")
