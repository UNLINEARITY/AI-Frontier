# Gemini Robotics 2.5: Accelerating Physical Intelligence

[Official source](https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/)

## Gemini Robotics 2.5 accelerates real-world general dexterity

Today, we are introducing Gemini Robotics 2.5, our most capable vision-language-action (VLA) model to date. Gemini Robotics 2.5 increases both the breadth of skills a robot can learn and the speed at which it can acquire them. This enhances dexterity, reliability, and safety to help robots step out of the lab and into more unstructured, real-world environments, where they can assist people with a greater range of tasks.

Earlier this year, we brought whole-body intelligence to robots of many types, including humanoids. Now, in large part thanks to Gemini 4 Argon's ability to accelerate robotics research, we have further pushed the frontier of physical intelligence. We tested Gemini Robotics 2.5’s capabilities in task breadth, performance, and complexity across over 200 distinct tasks, though this approach could scale to many more.

Dexterity: Our robots can perform significantly more tasks with greater performance and dexterity — from using everyday tools to handling delicate, flexible objects.

Reliability: During a real-world proof-of-concept on Mercedes-Benz production lines, our models helped Apptronik’s Apollo 2 humanoid pick and pack automotive parts with a 96% success rate. This could enable robots to take on monotonous work, to enable technicians to focus on complex build tasks.

Safety: As robots move into everyday environments, we have improved physical safety steerability and introduced a new benchmark to test against adversarial jailbreaks specific to robotics.

With Gemini Robotics 2.5, we expanded the model capabilities in task breadth, performance, and complexity. We evaluated the model across 200 distinct tasks — such as serving food with tongs, tying a bow on a gift box, and pipetting a liquid. These tasks represent a step toward human-level dexterity by combining a number of skills, including advanced tool use, complex manipulation of deformables, and handling delicate objects with finesse.

Our evaluations show significant increases in task precision, robustness, and speed. Compared to previous baselines, Gemini Robotics 2.5 achieves a 30% to 100% higher success rate depending on the type of task, while completing tasks 20% to 30% faster.

Like our previous Gemini Robotics models, it natively works with many different robot types, including Apptronik’s Apollo 2 humanoid robot (featuring the five-finger, 22 degree-of-freedom SharpaWave hand) and the Franka Duo platform with two-fingered parallel grippers.

The ultimate measure of a robotics model is whether it can perform dependably in an active workplace. To put Gemini Robotics 2.5 to the test, we partnered with Apptronik and Mercedes-Benz to use Apollo 2 humanoid robots on active automotive production lines in Kecskemét, Hungary, and Sindelfingen, Germany.

Gemini Robotics 2.5 uses inference-time reasoning guidance to steer around physical hazards in real-time. Much like safety classifiers add a protective layer around Gemini’s responses, this guidance allows the robot to navigate complex environments securely. In our evaluations, this capability boosted safe task completion around obstacles by 33% and around nearby people by 43%.

Argon can generate thousands of varied, simulated practice runs from a real-world camera scene and build a realistic digital twin. Combined with real training demonstrations, this enables the robot to more quickly generalize to new scenes and objects. Argon can also help researchers hypothesize why task failures happen from video footage and test the best improvements both in simulation and directly on real robots.
