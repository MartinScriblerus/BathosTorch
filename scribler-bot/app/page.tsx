import Image from "next/image";
import UIContainer from "./components/UIContainer";

export default function Home() {

  return (
    <div className="flex flex-col max-h-[100vh] max-w-[100vw] flex-1 items-center justify-center bg-zinc-50 font-sans dark:bg-black">
      <UIContainer />
    </div>
  );
}
