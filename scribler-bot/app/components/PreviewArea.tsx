import { PreviewAreaProps } from "../constants";

export default function PreviewArea(props: PreviewAreaProps) {
    const {currentStory, updatePosts, currentUser, postsLength} = props;
    console.log(`UserName is ${currentUser ? currentUser.name : "No User!"}`)
    return (
        <div className="flex justify-end col-span-4 w-[100%]">
            <button  className="flex justify-end px-2"
                style={{
                    background: "teal", 
                    color: "rgba(255,255,255,.92)",
                    cursor: "pointer",
                }} 
                onClick={() => currentUser?.id && updatePosts({
                    id: postsLength + 1,
                    author_id: currentUser.id,
                    text: currentStory,
                    created_at: new Date(Date.now()),
                    likes: 0,
                })}
            >
            Post Story
        </button>
        </div>
    )
}