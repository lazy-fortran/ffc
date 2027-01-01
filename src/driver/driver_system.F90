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
  use driver_files, only: text, stop_with
#endif
  implicit none
  private
  public :: own_folder, remove_file, set_environment, start, pass, become, own_system, passing_name, is_passing_name

#ifdef __fortos__
  character(len=*), parameter :: own_system = 'fortos'
  integer(int64), parameter :: processes = 5, own_stream = -1
  integer(int64), parameter :: rights = 4 + 8       ! files and the start of programs
  integer(int64), parameter :: most_time = 2000000000, most_output = 268435456
  type, bind(c) :: request_record                   ! for operation 42, see design/PROCESSES.md of FortOS
    integer(int64) :: number(11)
    character(len=1) :: name(60), words(600)
  end type request_record
  character(len=:), allocatable, save :: program_name, passing_start
  character(len=:), allocatable, target, save :: program_bytes
  integer(int64), target, save :: written           ! bytes of the output
  external :: fortrt_system_call
#else
  character(len=*), parameter :: own_system = 'linux'         ! or macOS, which is no target for others
  character(kind=c_char), allocatable, save :: passing_folder(:)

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
    function memory_file(name, options) bind(c) result(unit)
      import :: c_char, c_int
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int), value :: options
      integer(c_int) :: unit
    end function memory_file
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
    function mkstemp(name) bind(c) result(unit)
      import :: c_char, c_int
      character(kind=c_char), intent(inout) :: name(*)
      integer(c_int) :: unit
    end function mkstemp
    function read_bytes(unit, place, count) bind(c, name='read') result(r)
      import :: c_char, c_int, c_size_t
      integer(c_int), value :: unit
      character(kind=c_char), intent(inout) :: place(*)
      integer(c_size_t), value :: count
      integer(c_size_t) :: r
    end function read_bytes
    function write_bytes(unit, place, count) bind(c, name='write') result(r)
      import :: c_char, c_int, c_size_t
      integer(c_int), value :: unit
      character(kind=c_char), intent(in) :: place(*)
      integer(c_size_t), value :: count
      integer(c_size_t) :: r
    end function write_bytes
    function lseek(unit, place, start) bind(c) result(r)
      import :: c_int, c_int64_t
      integer(c_int), value :: unit, start
      integer(c_int64_t), value :: place
      integer(c_int64_t) :: r
    end function lseek
    function close_unit(unit) bind(c, name='close') result(r)
      import :: c_int
      integer(c_int), value :: unit
      integer(c_int) :: r
    end function close_unit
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
    function posix_spawn_file_actions_adddup2(actions, from, to) bind(c) result(r)
      import :: c_int, c_int64_t
      integer(c_int64_t), intent(inout) :: actions(*)
      integer(c_int), value :: from, to
      integer(c_int) :: r
    end function posix_spawn_file_actions_adddup2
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

  function passing_name(name) result(path)           ! a program cannot make folders here
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: path
    character(len=20) :: number
    if (.not. allocated(passing_start)) then         ! cycles of the processor since the start, no other command has the same
      write (number, '(i0)') system_call(29, 6_int64, 3_int64)
      passing_start = '/tmp/ffc.'//trim(number)//'.'
    end if
    path = passing_start//name
  end function passing_name

  logical function is_passing_name(path) result(answer)
    character(len=*), intent(in) :: path
    answer = allocated(passing_start)
    if (answer) answer = index(path, passing_start) == 1
  end function is_passing_name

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
      call c_f_procpointer(transfer(dlsym(behind_this_program, for_c('proc_pidpath')), no_procedure), path_of)
      if (associated(path_of)) length = path_of(getpid(), place, size(place, kind=c_int))
    end if
    folder = ''
    do i = 1, length
      folder = folder//place(i)
    end do
    folder = folder(:max(index(folder, '/', back=.true.) - 1, 0))
  end function own_folder

  function folder_for_all() result(folder)
    character(len=:), allocatable :: folder
    integer :: length
    call get_environment_variable('TMPDIR', length=length)
    allocate (character(len=length) :: folder)
    if (length > 0) call get_environment_variable('TMPDIR', folder)
    if (length == 0) folder = '/tmp'
  end function folder_for_all

  ! Of a file for other programs, in a folder that is made with the first one and gone at the end of the command
  function passing_name(name) result(path)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: path
    type(c_funptr) :: ignored_procedure
    integer(c_int) :: ignored_status
    integer(c_int), parameter :: hangup = 1, interrupt = 2, terminate = 15
    if (.not. allocated(passing_folder)) then
      passing_folder = for_c(folder_for_all()//'/ffc.XXXXXX')
      if (.not. c_associated(mkdtemp(passing_folder))) then
        deallocate (passing_folder)
        call stop_with('cannot make a folder for passing files')
      end if
      ignored_status = atexit(c_funloc(remove_folder))
      ignored_procedure = signal(hangup, c_funloc(end_by_signal))
      ignored_procedure = signal(interrupt, c_funloc(end_by_signal))
      ignored_procedure = signal(terminate, c_funloc(end_by_signal))
    end if
    path = passing_start()//name
  end function passing_name

  function passing_start() result(start)             ! of the names above
    character(len=:), allocatable :: start
    integer :: i
    allocate (character(len=size(passing_folder)) :: start)
    do i = 1, len(start) - 1
      start(i:i) = passing_folder(i)
    end do
    start(len(start):) = '/'
  end function passing_start

  logical function is_passing_name(path) result(answer)
    character(len=*), intent(in) :: path
    answer = allocated(passing_folder)
    if (answer) answer = index(path, passing_start()) == 1
  end function is_passing_name

  subroutine remove_folder() bind(c)
    type(text) :: words(3)
    integer :: status
    if (.not. allocated(passing_folder)) return
    if (rmdir(passing_folder) == 0) return
    words(1)%s = 'rm'
    words(2)%s = '-rf'
    words(3)%s = passing_start()
    call start(words, status)
  end subroutine remove_folder

  subroutine end_by_signal(number) bind(c)
    integer(c_int), value :: number
    call remove_folder()
    call end_at_once(128 + number)
  end subroutine end_by_signal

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

  ! Runs a program with its arguments until it ends. units: for its input, its output and its messages instead of those of this one
  subroutine start(words, status, units)
    type(text), intent(in) :: words(:)
    integer, intent(out) :: status                   ! 127: it did not start
    integer(c_int), intent(in), optional :: units(0:2)
    type(c_word), allocatable, target :: copy(:)
    type(c_ptr), allocatable :: list(:)
    integer(c_int64_t) :: actions(64)                ! more than the 80 bytes of the C library
    integer(c_int) :: process, ended, ignored, i
    call list_words(words, copy, list)
    ignored = posix_spawn_file_actions_init(actions)
    if (present(units)) then
      do i = 0, 2
        ignored = posix_spawn_file_actions_adddup2(actions, units(i), i)
      end do
    end if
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
    integer(c_int) :: units(0:2)
    integer(c_size_t) :: done, count
    integer :: i
    do i = 0, 2
      units(i) = file_without_name()
    end do
    done = 0
    do while (done < len(input))
      count = write_bytes(units(0), input(done + 1:), len(input) - done)
      if (count <= 0) call stop_with('no room for passing files')
      done = done + count
    end do
    if (lseek(units(0), 0_c_int64_t, 0_c_int) /= 0) call stop_with('cannot read passing files')
    call start(words, status, units)
    call take_all(units(1), output)
    call take_all(units(2), messages)
    i = close_unit(units(0))
  end subroutine pass

  ! In memory on Linux. Files in a folder that come and go took half of the time when many commands ran at once
  function file_without_name() result(unit)
    integer(c_int) :: unit
    integer(c_int), parameter :: not_for_programs = 1
    procedure(memory_file), pointer :: make
    character(kind=c_char), allocatable :: name(:)
    type(c_ptr) :: found
    integer(c_int) :: ignored
    unit = -1
    found = dlsym(behind_this_program, for_c('memfd_create'))
    if (c_associated(found)) then
      call c_f_procpointer(transfer(found, no_procedure), make)
      unit = make(for_c('ffc'), not_for_programs)
    end if
    if (unit >= 0) return
    name = for_c(folder_for_all()//'/ffc.XXXXXX')
    unit = mkstemp(name)
    if (unit < 0) call stop_with('cannot make passing files')
    ignored = unlink(name)
  end function file_without_name

  subroutine take_all(unit, content)                 ! of a file that ends with this
    integer(c_int), intent(in) :: unit
    character(len=:), allocatable, intent(out) :: content
    integer(c_int), parameter :: behind_all = 2
    integer(c_size_t) :: done, count
    integer(c_int64_t) :: bytes
    bytes = lseek(unit, 0_c_int64_t, behind_all)
    allocate (character(len=max(bytes, 0_c_int64_t)) :: content)
    bytes = lseek(unit, 0_c_int64_t, 0_c_int)
    done = 0
    do while (done < len(content))
      count = read_bytes(unit, content(done + 1:), len(content) - done)
      if (count <= 0) exit
      done = done + count
    end do
    bytes = close_unit(unit)
  end subroutine take_all

#endif

end module driver_system
