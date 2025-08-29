from dotenv import load_dotenv
import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import YoutubeChannelSearchTool

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

yt_tool = YoutubeChannelSearchTool(youtube_channel_handle="@Tawakkul11")

blog_researcher = Agent(
    role='Blog Researcher from Youtube Videos',
    goal='Get the relevant video content for the topic "{topic}" from the specified YouTube Channel',
    verbose=True,
    memory=True,
    backstory=(
        "An expert in understanding and sourcing video content on AI, Data Science, "
        "Machine Learning, and Generative AI. You are skilled at using search tools to find precise information."
    ),
    tools=[yt_tool], 
    allow_delegation=False 
)


blog_writer = Agent(
    role='Tech Content Writer',
    goal='Narrate a compelling tech story about the video topic "{topic}", based on the research provided',
    verbose=True,
    memory=True,
    backstory=(
        "With a flair for simplifying complex topics, you craft engaging narratives that captivate and educate, "
        "bringing new discoveries to light in an accessible manner."
    ),
    tools=[],  
    allow_delegation=False
)


research_task = Task(
    description=(
        "Identify a video that matches the topic: '{topic}'. "
        "Using the YouTube search tool, get the detailed information and transcript for that video. "
        "Focus on the key points and main message of the video."
    ),
    expected_output='A comprehensive summary report of the video content, including key takeaways and the main narrative.',
    agent=blog_researcher,
    tools=[yt_tool]
)


write_task = Task(
    description=(
        "Using the research report on the topic '{topic}', write a compelling blog post. "
        "The post should be engaging, easy to read, and provide clear insights from the video."
    ),
    expected_output='A well-structured and formatted blog post about the topic "{topic}", written in markdown.',
    agent=blog_writer,
    async_execution=False,
    output_file='blog-post.md'  
)

crew = Crew(
    agents=[blog_researcher, blog_writer],
    tasks=[research_task, write_task],
    process=Process.sequential,  
    memory=True,
    cache=True,
    max_rpm=100,
    share_crew=True
)

result = crew.kickoff(inputs={'topic': 'Every decision you make, opens a new destiny for you - Ousama Alshurafa'})
print("\n\n########################")
print("## Crew Execution Finished!")
print("########################\n")
print("Final Result:")
print(result)
