!> The C mode. Each program in test/c prints the same and ends with the same status as when gcc translates it, as machine code and as
!> WebAssembly module, which Node runs. The compiler built with F1 and the one built with gfortran, which checks every index, write the
!> same. Invalid programs are rejected with the right line.
program test_c
  use test_tools
  implicit none
  character(len=*), parameter :: newline = new_line('a')
  character(len=*), parameter :: library = ' library/start.c library/files.c library/memory.c library/sort.c library/text.c'// &
    ' library/numbers.c library/math.c library/time.c'
  character(len=:), allocatable :: names
  integer :: count
  call begin('c')
  call step('list of the programs', 'ls test/c > $work/names; mkdir $work/files; ln -s $fortrt/c $work/files/library')
  call step('names of the library', '(cd $work/files && find -L library -type f) > $work/library.names')
  names = content(work//'/names')
  count = 0
  do while (len(names) > 0)
    call compare(first_line(names))
    count = count + 1
  end do
  call reject('undeclared name', 'int main(void) {'//newline//'  return a;'//newline//'}'//newline, 2)
  call reject('missing semicolon', 'int a'//newline//'int b;'//newline, 2)
  call reject('assignment to a number', 'void f(void) {'//newline//newline//'  3 = 4;'//newline//'}'//newline, 3)
  call reject('missing member', 'struct s { int a; } s;'//newline//'int f(void) { return s.b; }'//newline, 2)
  call reject('call of a number', 'int f(int a) { return a(1); }'//newline, 1)
  call reject('open condition', '#if 1'//newline//'int a;'//newline, 0)
  call reject('missing file', 'int a;'//newline//'#include "none.h"'//newline, 2)
  print '(a,i0,a)', 'C: ', count, ' programs as with gcc, 7 invalid ones rejected'

contains

  subroutine translate(name, commands, output)
    character(len=*), intent(in) :: name, commands, output
    call save_text(work//'/files/commands', commands)
    call step('archive of '//name, 'cp test/c/'//name//' $work/files && '// &
              'tar -chf $work/in.tar --format=ustar -C $work/files commands '//name//' -T $work/library.names')
    call step(name, '$chain/starter $build/c_to_a2 < $work/in.tar > '//output)
    call step(name//' by the compiler of gfortran', '$build/host-c_to_a2 < $work/in.tar > $work/host')
    call step(name//': the compilers built with F1 and gfortran do not write the same', 'cmp '//output//' $work/host')
  end subroutine translate

  subroutine compare(name)
    character(len=*), intent(in) :: name
    integer :: wanted
    call translate(name, '-I library/include '//name//library, '$work/ours.a2')
    call step(name//' in a2', 'cat src/program_start.a2 $work/ours.a2 | $chain/starter $chain/a2 > $work/program')
    call translate(name, '-W -I library/include '//name//library, '$work/program.wasm')
    call step(name//' by gcc', 'gcc -w -O0 -fsigned-char -o $work/gcc test/c/'//name//' -lm')
    wanted = status_of('cd $work && ./gcc > wanted 2> gcc.messages')
    call save_text(work//'/files/arguments', 'program')
    call step('arguments', 'tar -cf $work/arguments.tar --format=ustar -C $work/files arguments')
    call check(name//' as machine code', '$chain/starter $work/program', wanted)
    call check(name//' as module', 'node webassembly/run.js $work/program.wasm', wanted)
  end subroutine compare

  !> The program writes an archive, in which the file - is what it prints
  subroutine check(name, command, wanted)
    character(len=*), intent(in) :: name, command
    integer, intent(in) :: wanted
    integer :: status
    status = status_of('timeout 60 '//command//' < $work/arguments.tar > $work/got.tar 2> $work/got.messages')
    call step(name//', status '//number_text(status), &
              'tar -xOf $work/got.tar -- - > $work/got || { cat $work/got.messages >&2; exit 1; }')
    if (first_difference(work//'/got', work//'/wanted') /= '') &
      call fail(name//': '//first_difference(work//'/got', work//'/wanted'))
    if (status /= wanted) call fail(name//': status '//number_text(status)//' instead of '//number_text(wanted))
  end subroutine check

  subroutine reject(name, text, line)
    character(len=*), intent(in) :: name, text
    integer, intent(in) :: line                      ! 0 for any
    integer :: status
    call save_text(work//'/files/a.c', text)
    call save_text(work//'/files/commands', 'a.c')
    call step(name, 'tar -cf $work/in.tar --format=ustar -C $work/files commands a.c')
    status = status_of('timeout 60 $chain/starter $build/c_to_a2 < $work/in.tar > /dev/null 2> $work/messages')
    if (status == 0) call fail(name//' is accepted')
    if (line > 0 .and. index(content(work//'/messages'), 'a.c:'//number_text(line)//':') == 0) &
      call fail(name//': '//content(work//'/messages'))
  end subroutine reject

end program test_c
