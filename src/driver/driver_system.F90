! What the command needs of Linux, macOS or FortOS: its own folder, a folder for passing files that is gone at the end, and other programs, which
! it starts without a shell
module driver_system
#ifdef __fortos__
  use, intrinsic :: iso_c_binding, only: c_loc
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: text, read_file
#else
  use, intrinsic :: iso_c_binding, only: c_int, c_size_t, c_int64_t, c_ptr, c_funptr, c_char, c_null_char, c_null_ptr, c_loc, &
                                         c_funloc, c_associated, c_f_pointer, c_f_procpointer, c_intptr_t
  use driver_files, only: text, read_file, write_file
#endif
  implicit none
  private
  public :: own_folder, make_folder, remove_file, set_environment, start, pass, become, own_system, passing_name

#ifdef __fortos__
  character(len=*), parameter :: own_system = 'fortos'
  integer(int64), parameter :: processes = 5, own_stream = -1
  integer(int64), parameter :: rights = 4 + 8       ! files and the start of programs
  integer(int64), parameter :: most_time = 2000000000, most_output = 268435456
  type, bind(c) :: request_record                   ! for operation 42, see design/PROCESSES.md of FortOS
    integer(int64) :: number(11)
    character(len=1) :: name(60), words(600)
  end type request_record
  character(len=:), allocatable, save :: program_name
  character(len=:), allocatable, target, save :: program_bytes
  integer(int64), target, save :: written           ! bytes of the output
  external :: fortrt_system_call
#else
  character(len=*), parameter :: own_system = 'linux'         ! or macOS, which is no target for others
  character(kind=c_char), allocatable, save :: passing_folder(:)
  integer(c_int), parameter :: write_only = 1, readable = 420
  integer(c_int) :: to_create = 64, to_empty = 512  ! those of Linux

  type :: c_word
    character(kind=c_char), allocatable :: c(:)
  end type c_word

  integer(c_intptr_t), parameter :: behind_this_program = -1
  type(c_funptr) :: no_procedure                    ! only its type counts

  abstract interface
    function path_of_process(process, place, bytes) bind(c) result(length)
      import :: c_char, c_int
      integer(c_int), value :: process, bytes
      character(kind=c_char), intent(inout) :: place(*)
      integer(c_int) :: length
    end function path_of_process
  end interface

  interface
    function getpid() bind(c) result(process)
      import :: c_int
      integer(c_int) :: process
    end function getpid
    function readlink(path, place, length) bind(c) result(r)
      import :: c_char, c_size_t
      character(kind=c_char), intent(in) :: path(*)
      character(kind=c_char), intent(inout) :: place(*)
      integer(c_size_t), value :: length
      integer(c_size_t) :: r
    end function readlink
    function mkdtemp(name) bind(c) result(r)
      import :: c_char, c_ptr
      character(kind=c_char), intent(inout) :: name(*)
      type(c_ptr) :: r
    end function mkdtemp
    function setenv(name, value, overwrite) bind(c) result(r)
      import :: c_char, c_int
      character(kind=c_char), intent(in) :: name(*), value(*)
      integer(c_int), value :: overwrite
      integer(c_int) :: r
    end function setenv
    function unlink(name) bind(c) result(r)
      import :: c_char, c_int
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int) :: r
    end function unlink
    function rmdir(name) bind(c) result(r)
      import :: c_char, c_int
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int) :: r
    end function rmdir
    function atexit(procedure) bind(c) result(r)
      import :: c_funptr, c_int
      type(c_funptr), value :: procedure
      integer(c_int) :: r
    end function atexit
    function signal(number, procedure) bind(c) result(r)
      import :: c_funptr, c_int
      integer(c_int), value :: number
      type(c_funptr), value :: procedure
      type(c_funptr) :: r
    end function signal
    subroutine end_at_once(status) bind(c, name='_exit')
      import :: c_int
      integer(c_int), value :: status
    end subroutine end_at_once
    function execvp(name, words) bind(c) result(r)
      import :: c_char, c_int, c_ptr
      character(kind=c_char), intent(in) :: name(*)
      type(c_ptr), intent(in) :: words(*)
      integer(c_int) :: r
    end function execvp
    function posix_spawnp(process, name, actions, attributes, words, environment) bind(c) result(r)
      import :: c_char, c_int, c_int64_t, c_ptr
      integer(c_int), intent(out) :: process
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int64_t), intent(in) :: actions(*)
      type(c_ptr), value :: attributes
      type(c_ptr), intent(in) :: words(*)
      type(c_ptr), value :: environment
      integer(c_int) :: r
    end function posix_spawnp
    function posix_spawn_file_actions_init(actions) bind(c) result(r)
      import :: c_int, c_int64_t
      integer(c_int64_t), intent(inout) :: actions(*)
      integer(c_int) :: r
    end function posix_spawn_file_actions_init
    function posix_spawn_file_actions_addopen(actions, unit, name, flags, mode) bind(c) result(r)
      import :: c_char, c_int, c_int64_t
      integer(c_int64_t), intent(inout) :: actions(*)
      integer(c_int), value :: unit, flags, mode
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int) :: r
    end function posix_spawn_file_actions_addopen
    function posix_spawn_file_actions_destroy(actions) bind(c) result(r)
      import :: c_int, c_int64_t
      integer(c_int64_t), intent(inout) :: actions(*)
      integer(c_int) :: r
    end function posix_spawn_file_actions_destroy
    function dlsym(library, name) bind(c) result(r)
      import :: c_char, c_intptr_t, c_ptr
      integer(c_intptr_t), value :: library
      character(kind=c_char), intent(in) :: name(*)
      type(c_ptr) :: r
    end function dlsym
    function waitpid(process, status, options) bind(c) result(r)
      import :: c_int
      integer(c_int), value :: process, options
      integer(c_int), intent(inout) :: status
      integer(c_int) :: r
    end function waitpid
  end interface

#endif

contains
#ifdef __fortos__

  !> FortOS has no working folder and no links, so a program cannot learn where it stands
  function own_folder() result(folder)
    character(len=:), allocatable :: folder
    folder = '/opt/fortos/lib/ffc'
  end function own_folder

  function make_folder(start) result(folder)         ! start: of its name. It is only a name, see passing_name
    character(len=*), intent(in) :: start
    character(len=:), allocatable :: folder
    character(len=20) :: number
    integer(int64) :: own
    own = system_call(29, 6_int64, 3_int64)          ! cycles of the processor since the start, no other command has the same
    write (number, '(i0)') own
    folder = start//trim(number)
  end function make_folder

  function passing_name(folder, name) result(path)   ! a program cannot make folders here
    character(len=*), intent(in) :: folder, name
    character(len=:), allocatable :: path
    path = folder//'.'//name
  end function passing_name

  subroutine remove_file(name)
    character(len=*), intent(in) :: name
    integer :: unit, state
    open (newunit=unit, file=name, status='old', iostat=state)
    if (state == 0) close (unit, status='delete', iostat=state)
  end subroutine remove_file

  subroutine set_environment(name, value)            ! programs have none
    character(len=*), intent(in) :: name, value
    if (len(name) + len(value) == 0) return
  end subroutine set_environment

  subroutine become(words)
    type(text), intent(in) :: words(:)
    integer :: status
    call start(words, status)
    if (status /= 127) stop status, quiet=.true.
  end subroutine become

  subroutine start(words, status)                    ! its output goes where that of this program goes
    type(text), intent(in) :: words(:)
    integer, intent(out) :: status
    character(len=1), target :: nothing(1)
    type(request_record), target :: request
    integer(int64) :: process
    nothing = ' '
    request%number(3:4) = [place_of(nothing(1:1)), 0_int64]
    request%number(5:6) = [place_of(nothing(1:1)), own_stream]
    request%number(11) = 0
    call begin(words, request, process)
    status = 127
    if (process > 0) status = status_of(process)
  end subroutine start

  subroutine pass(words, status, input, output, messages)
    type(text), intent(in) :: words(:)
    integer, intent(out) :: status
    character(len=*), intent(in), target :: input
    character(len=:), allocatable, intent(out) :: output, messages
    character(len=:), allocatable, target :: room    ! only what is used becomes memory
    character(len=1), target :: part(4096)
    type(request_record), target :: request
    integer(int64), target :: pair(2)
    integer(int64) :: process, got, ignored
    integer :: i
    status = 127
    messages = ''
    output = ''
    pair = 0
    if (system_call(50, processes, transfer(c_loc(pair), 0_int64)) /= 0) return
    allocate (character(len=most_output) :: room)
    request%number(3:4) = [transfer(c_loc(input), 0_int64), len(input, int64)]
    request%number(5:6) = [transfer(c_loc(room), 0_int64), most_output]
    request%number(11) = ishft(pair(2), 16)
    call begin(words, request, process)
    ignored = system_call(53, pair(2), 0_int64)      ! so that the queue ends with the program
    do while (process > 0)
      got = system_call(52, pair(1), transfer(c_loc(part), 0_int64), size(part, kind=int64))
      if (got <= 0) exit
      do i = 1, int(got)
        messages = messages//part(i)
      end do
    end do
    ignored = system_call(53, pair(1), 0_int64)
    if (process <= 0) return
    status = status_of(process)
    output = room(:written)
  end subroutine pass

  subroutine begin(words, request, process)          ! input and output stand in the request
    type(text), intent(in) :: words(:)
    type(request_record), intent(inout), target :: request
    integer(int64), intent(out) :: process           ! 0: it did not start
    character(len=:), allocatable :: line
    logical :: is_there
    integer :: i
    process = 0
    if (.not. allocated(program_name)) program_name = ''
    if (program_name /= words(1)%s) then             ! it is often the same one
      program_name = ''
      call read_file(words(1)%s, program_bytes, is_there)
      if (.not. is_there) return
      program_name = words(1)%s
    end if
    line = ''
    do i = 2, size(words)
      if (scan(words(i)%s, ' ') > 0) return          ! the system divides the line at its blanks
      line = line//words(i)%s//' '
    end do
    if (len(line) > size(request%words)) return
    request%name = ' '
    line = line//repeat(' ', size(request%words) - len(line))
    request%words = [(line(i:i), i=1, size(request%words))]
    do i = index(program_name, '/', back=.true.) + 1, len(program_name)
      if (i - index(program_name, '/', back=.true.) <= size(request%name)) &
        request%name(i - index(program_name, '/', back=.true.)) = program_name(i:i)
    end do
    written = 0
    request%number(1:2) = [transfer(c_loc(program_bytes), 0_int64), len(program_bytes, int64)]
    request%number(7:10) = [transfer(c_loc(written), 0_int64), rights, most_time, 0_int64]
    process = system_call(42, processes, transfer(c_loc(request), 0_int64))
  end subroutine begin

  integer function status_of(process) result(status) ! waits for its end
    integer(int64), intent(in) :: process
    integer(int64), target :: item(2)
    integer(int64) :: ignored
    item = [2_int64, process]
    ignored = system_call(59, processes, transfer(c_loc(item), 0_int64), 1_int64, -1_int64)
    status = int(system_call(43, processes, process, 0_int64))
  end function status_of

  integer(int64) function place_of(bytes) result(place)
    character(len=1), intent(in), target :: bytes(:)
    place = transfer(c_loc(bytes), 0_int64)
  end function place_of

  integer(int64) function system_call(number, handle, a, b, c) result(answer)
    integer, intent(in) :: number
    integer(int64), intent(in) :: handle, a
    integer(int64), intent(in), optional :: b, c
    integer(int64) :: more(2)
    more = 0
    if (present(b)) more(1) = b
    if (present(c)) more(2) = c
    call fortrt_system_call(int(number, int64), handle, a, more(1), more(2), 0_int64, 0_int64, answer)
  end function system_call

#else

  function environment() result(list)                ! environ of the C library. A variable with bind(c) would be another one
    type(c_ptr) :: list
    type(c_ptr), pointer :: found
    call c_f_pointer(dlsym(behind_this_program, for_c('environ')), found)
    list = found
  end function environment

  function for_c(s) result(c)
    character(len=*), intent(in) :: s
    character(kind=c_char) :: c(len(s) + 1)
    integer :: i
    do i = 1, len(s)
      c(i) = s(i:i)
    end do
    c(len(s) + 1) = c_null_char
  end function for_c

  function own_folder() result(folder)               ! of the program that runs, without / at the end
    character(len=:), allocatable :: folder
    character(kind=c_char) :: place(4096)
    integer :: i, length
    procedure(path_of_process), pointer :: path_of
    length = int(readlink(for_c('/proc/self/exe'), place, size(place, kind=c_size_t)))
    if (length < 0) then                             ! on macOS
      to_create = 512
      to_empty = 1024
      call c_f_procpointer(transfer(dlsym(behind_this_program, for_c('proc_pidpath')), no_procedure), path_of)
      if (associated(path_of)) length = path_of(getpid(), place, size(place, kind=c_int))
    end if
    folder = ''
    do i = 1, length
      folder = folder//place(i)
    end do
    folder = folder(:max(index(folder, '/', back=.true.) - 1, 0))
  end function own_folder

  function make_folder(start) result(folder)         ! start: of its name. Empty: not possible. It is gone at the end of the command
    character(len=*), intent(in) :: start
    character(len=:), allocatable :: folder
    type(c_funptr) :: ignored_procedure
    integer(c_int) :: ignored_status
    integer(c_int), parameter :: hangup = 1, interrupt = 2, terminate = 15
    integer :: i
    folder = ''
    passing_folder = for_c(start//'XXXXXX')
    if (.not. c_associated(mkdtemp(passing_folder))) then
      deallocate (passing_folder)
      return
    end if
    do i = 1, size(passing_folder) - 1
      folder = folder//passing_folder(i)
    end do
    ignored_status = atexit(c_funloc(remove_folder))
    ignored_procedure = signal(hangup, c_funloc(end_by_signal))
    ignored_procedure = signal(interrupt, c_funloc(end_by_signal))
    ignored_procedure = signal(terminate, c_funloc(end_by_signal))
  end function make_folder

  subroutine remove_folder() bind(c)                 ! usually it has only these files
    character(len=12), parameter :: usual(7) = [character(len=12) :: 'omp_lib.h', 'input', &
      'output', 'messages', 'cpp', 'nothing', 'program.f90']
    character(len=:), allocatable :: folder
    type(text), allocatable :: words(:)
    integer(c_int) :: ignored
    integer :: i, status
    if (.not. allocated(passing_folder)) return
    folder = ''
    do i = 1, size(passing_folder) - 1
      folder = folder//passing_folder(i)
    end do
    do i = 1, size(usual)
      ignored = unlink(for_c(folder//'/'//trim(usual(i))))
    end do
    if (rmdir(passing_folder) == 0) return
    allocate (words(3))
    words(1)%s = 'rm'
    words(2)%s = '-rf'
    words(3)%s = folder
    call start(words, status)
  end subroutine remove_folder

  subroutine end_by_signal(number) bind(c)
    integer(c_int), value :: number
    call remove_folder()
    call end_at_once(128 + number)
  end subroutine end_by_signal

  function passing_name(folder, name) result(path)
    character(len=*), intent(in) :: folder, name
    character(len=:), allocatable :: path
    path = folder//'/'//name
  end function passing_name

  subroutine remove_file(name)
    character(len=*), intent(in) :: name
    integer(c_int) :: ignored
    ignored = unlink(for_c(name))
  end subroutine remove_file

  subroutine set_environment(name, value)
    character(len=*), intent(in) :: name, value
    integer(c_int) :: ignored
    ignored = setenv(for_c(name), for_c(value), 1_c_int)
  end subroutine set_environment

  subroutine list_words(words, copy, list)           ! list: argv for C, with places in the copy
    type(text), intent(in) :: words(:)
    type(c_word), allocatable, target, intent(inout) :: copy(:)
    type(c_ptr), allocatable, intent(out) :: list(:)
    integer :: i
    allocate (copy(size(words)), list(size(words) + 1))
    do i = 1, size(words)
      copy(i)%c = for_c(words(i)%s)
      list(i) = c_loc(copy(i)%c)
    end do
    list(size(words) + 1) = c_null_ptr
  end subroutine list_words

  subroutine become(words)                           ! another program takes the place of this one
    type(text), intent(in) :: words(:)
    type(c_word), allocatable, target :: copy(:)
    type(c_ptr), allocatable :: list(:)
    integer(c_int) :: ignored
    call list_words(words, copy, list)
    ignored = execvp(copy(1)%c, list)
  end subroutine become

  ! Runs a program with its arguments until it ends. The names of files for its input, its output and its messages can be left out
  subroutine start(words, status, input, output, messages)
    type(text), intent(in) :: words(:)
    integer, intent(out) :: status                   ! 127: it did not start
    character(len=*), intent(in), optional :: input, output, messages
    type(c_word), allocatable, target :: copy(:)
    type(c_ptr), allocatable :: list(:)
    integer(c_int64_t) :: actions(64)                ! more than the 80 bytes of the C library
    integer(c_int) :: process, ended, ignored
    call list_words(words, copy, list)
    ignored = posix_spawn_file_actions_init(actions)
    if (present(input)) ignored = posix_spawn_file_actions_addopen(actions, 0_c_int, for_c(input), 0_c_int, 0_c_int)
    if (present(output)) ignored = &
      posix_spawn_file_actions_addopen(actions, 1_c_int, for_c(output), write_only + to_create + to_empty, readable)
    if (present(messages)) ignored = &
      posix_spawn_file_actions_addopen(actions, 2_c_int, for_c(messages), write_only + to_create + to_empty, readable)
    status = 127
    if (posix_spawnp(process, copy(1)%c, actions, c_null_ptr, list, environment()) == 0) then
      ended = 0
      do while (waitpid(process, ended, 0_c_int) /= process)
      end do
      status = ibits(ended, 8, 8)
      if (iand(ended, 127_c_int) /= 0) status = 128 + iand(ended, 127_c_int)       ! by a signal
    end if
    ignored = posix_spawn_file_actions_destroy(actions)
  end subroutine start

  !> Runs a program that reads the text input and gives two others
  subroutine pass(words, status, input, output, messages)
    type(text), intent(in) :: words(:)
    integer, intent(out) :: status                   ! 127: it did not start
    character(len=*), intent(in) :: input
    character(len=:), allocatable, intent(out) :: output, messages
    character(len=:), allocatable :: folder
    logical :: is_there
    integer :: i
    folder = ''
    do i = 1, size(passing_folder) - 1
      folder = folder//passing_folder(i)
    end do
    folder = folder//'/'
    call write_file(folder//'input', input)
    call start(words, status, folder//'input', folder//'output', folder//'messages')
    call read_file(folder//'output', output, is_there)
    if (.not. is_there) output = ''
    call read_file(folder//'messages', messages, is_there)
    if (.not. is_there) messages = ''
  end subroutine pass

#endif

end module driver_system
